"""Non-blocking voice alerts for very-near proximity warnings (no beep sounds)."""

from __future__ import annotations

import base64
import platform
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

PRIORITY_INFO = 1
PRIORITY_WARNING = 2
PRIORITY_CRITICAL = 3

ZONE_SAFE = "SAFE"
ZONE_CAUTION = "CAUTION"
ZONE_DANGER = "DANGER"


_POWERSHELL_TTS_SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = __RATE__
$synth.Volume = 100
while (($line = [Console]::In.ReadLine()) -ne $null) {
    if ($line -eq '__EXIT__') { break }
    if ($line.StartsWith('INTERRUPT|')) {
        $synth.SpeakAsyncCancelAll()
        $msg = $line.Substring(10)
        if ($msg.Length -gt 0) {
            [void]$synth.SpeakAsync($msg)
        }
    } elseif ($line.StartsWith('SAY|')) {
        $msg = $line.Substring(4)
        if ($msg.Length -gt 0) {
            [void]$synth.SpeakAsync($msg)
        }
    }
}
$synth.Dispose()
""".strip()


@dataclass(frozen=True)
class AlertEvent:
    """Represents a spoken alert request."""

    key: str
    message: str
    priority: int
    zone: str


class WindowsSpeechBackend:
    """Persistent Windows SAPI speech worker over PowerShell stdin."""

    def __init__(self, rate: int = 1) -> None:
        self._rate = max(-10, min(10, int(rate)))
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._available = platform.system() == "Windows"
        if self._available:
            self._start_process()

    def _start_process(self) -> None:
        script = _POWERSHELL_TTS_SCRIPT.replace("__RATE__", str(self._rate))
        encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-EncodedCommand", encoded],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                creationflags=creationflags,
            )
        except OSError:
            self._proc = None
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available and self._proc is not None and self._proc.poll() is None

    def speak(self, text: str, interrupt: bool = False) -> bool:
        """Send an utterance to the speech engine without blocking."""
        clean = " ".join(text.replace("|", " ").splitlines()).strip()
        if not clean or not self._available:
            return False

        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_process()
            if self._proc is None or self._proc.stdin is None:
                return False
            prefix = "INTERRUPT|" if interrupt else "SAY|"
            try:
                self._proc.stdin.write(f"{prefix}{clean}\n")
                self._proc.stdin.flush()
                return True
            except OSError:
                self._proc = None
                return False

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin is not None and self._proc.poll() is None:
                        self._proc.stdin.write("__EXIT__\n")
                        self._proc.stdin.flush()
                        self._proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    self._proc.kill()
                finally:
                    self._proc = None


class AlertManager:
    """Manages priority, cooldowns, escalation, and non-blocking voice delivery."""

    def __init__(
        self,
        enabled: bool = True,
        voice_rate: int = 1,
        critical_cooldown_s: float = 4.5,
        warning_cooldown_s: float = 6.0,
        info_cooldown_s: float = 8.0,
        speak_fn: Callable[[str, bool], bool] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.enabled = enabled
        self.critical_cooldown_s = critical_cooldown_s
        self.warning_cooldown_s = warning_cooldown_s
        self.info_cooldown_s = info_cooldown_s
        self._clock = clock_fn or time.monotonic

        self._backend: WindowsSpeechBackend | None = None
        if speak_fn is not None:
            self._speak_fn = speak_fn
        else:
            self._backend = WindowsSpeechBackend(rate=voice_rate)
            self._speak_fn = self._backend.speak

        self._last_spoken_by_key: dict[str, tuple[float, int]] = {}
        self._last_any_spoken_time: float = -999.0
        self._last_message: str = ""
        self._queue: queue.PriorityQueue[tuple[int, float, AlertEvent]] = queue.PriorityQueue()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._consume, daemon=True, name="voice-alert")
        self._worker.start()

    @property
    def last_message(self) -> str:
        return self._last_message

    def _cooldown_for(self, priority: int) -> float:
        if priority >= PRIORITY_CRITICAL:
            return self.critical_cooldown_s
        if priority == PRIORITY_WARNING:
            return self.warning_cooldown_s
        return self.info_cooldown_s

    def submit(self, event: AlertEvent) -> bool:
        """Evaluate cooldown/escalation and enqueue alert if it should be spoken."""
        if not self.enabled or not event.message.strip():
            return False

        now = self._clock()
        prev = self._last_spoken_by_key.get(event.key)
        cooldown = self._cooldown_for(event.priority)

        if prev is not None:
            prev_time, prev_prio = prev
            escalated = event.priority > prev_prio
            if not escalated and (now - prev_time) < cooldown:
                return False

        if event.priority < PRIORITY_CRITICAL and (now - self._last_any_spoken_time) < 1.3:
            return False

        self._last_spoken_by_key[event.key] = (now, event.priority)
        self._last_any_spoken_time = now
        self._last_message = event.message

        self._queue.put((-event.priority, now, event))
        return True

    def _consume(self) -> None:
        while not self._stop_event.is_set():
            try:
                _, _, event = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue

            if event.priority >= PRIORITY_CRITICAL:
                self._drain_lower_priority()
            self._speak_fn(event.message, event.priority >= PRIORITY_CRITICAL)

    def _drain_lower_priority(self) -> None:
        kept: list[tuple[int, float, AlertEvent]] = []
        while True:
            try:
                item = self._queue.get_nowait()
                if item[2].priority >= PRIORITY_CRITICAL:
                    kept.append(item)
            except queue.Empty:
                break
        for item in kept:
            self._queue.put(item)

    def close(self) -> None:
        self._stop_event.set()
        self._worker.join(timeout=1.0)
        if self._backend is not None:
            self._backend.close()


def format_proximity_alert(
    kind: str,
    label: str,
    zone: str,
    direction: str,
    distance_m: float | None,
) -> AlertEvent | None:
    """Build a spoken warning ONLY when an obstacle/person/pit/wall is very near (DANGER)."""
    if zone != ZONE_DANGER:
        return None

    dir_phrase = "ahead" if direction == "ahead" else f"on your {direction}"

    if kind == "pit":
        return AlertEvent(
            key="pit",
            message=f"Warning! Pit very near {dir_phrase}! Stop!",
            priority=PRIORITY_CRITICAL,
            zone=zone,
        )

    if kind == "wall":
        if distance_m is not None and distance_m > 0.75:
            return None
        return AlertEvent(
            key="wall",
            message="Warning! Very close to wall! Stop!",
            priority=PRIORITY_CRITICAL,
            zone=zone,
        )

    if kind == "face" or label == "person":
        return AlertEvent(
            key="person",
            message=f"Warning! Person very near {dir_phrase}!",
            priority=PRIORITY_CRITICAL,
            zone=zone,
        )

    return AlertEvent(
        key=f"{kind}:{label}",
        message=f"Warning! {label} very near {dir_phrase}!",
        priority=PRIORITY_CRITICAL,
        zone=zone,
    )


def format_held_object_alert(
    label: str,
    color: str,
) -> AlertEvent | None:
    """Build a spoken identification + colour announcement when user holds/touches an object."""
    clean_label = label.strip()
    if not clean_label or clean_label in ("person", "face", "pit", "wall"):
        return None
    clean_color = color.strip()
    if clean_color:
        msg = f"That's {clean_label}, colour {clean_color}."
    else:
        msg = f"That's {clean_label}."
    return AlertEvent(
        key=f"held:{clean_label}:{clean_color}",
        message=msg,
        priority=PRIORITY_WARNING,
        zone=ZONE_CAUTION,
    )
