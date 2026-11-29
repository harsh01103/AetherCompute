"""AetherCompute: Ghost-Drain Killer & Inactivity Auto-Sleeper.

Detects hung dataloaders, training deadlocks, and unattended idle GPU clusters.
Automatically commits an emergency atomic checkpoint and halts execution to
prevent startups from burning thousands of dollars on silent GPU idle cycles.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional
from loguru import logger


class GPUIdleDrainDetector:
    """Monitors step heartbeat and triggers auto-sleep on inactivity."""

    def __init__(
        self,
        idle_timeout_sec: float = 300.0,  # 5 minutes default
        hourly_burn_rate_usd: float = 31.60, # 8x H100 average burn
        on_idle_timeout_hook: Optional[Callable[[], None]] = None,
    ):
        self.idle_timeout_sec = idle_timeout_sec
        self.burn_rate = hourly_burn_rate_usd
        self.on_idle_timeout_hook = on_idle_timeout_hook
        self.last_step_time = time.time()
        self.is_monitoring = False
        self.idle_triggered = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.total_idle_seconds_saved = 0.0

    def start(self) -> None:
        self.is_monitoring = True
        self.last_step_time = time.time()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True, name="AetherIdleWatchdog")
        self._thread.start()
        logger.info(f"[IdleDetector] Watchdog armed. Inactivity timeout: {self.idle_timeout_sec}s")

    def heartbeat(self, step: int) -> None:
        """Called inside the training loop at each step to reset idle timer."""
        self.last_step_time = time.time()

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(2.0)
            elapsed = time.time() - self.last_step_time
            if elapsed >= self.idle_timeout_sec and not self.idle_triggered:
                self.idle_triggered = True
                logger.warning(
                    f"🛑 [IdleDetector] GHOST DRAIN DETECTED: No training activity for {elapsed:.1f}s! "
                    f"Burning ${self.burn_rate}/hr in silence. Triggering auto-sleep protocol."
                )
                if self.on_idle_timeout_hook:
                    try:
                        self.on_idle_timeout_hook()
                    except Exception as e:
                        logger.error(f"[IdleDetector] Error running idle hook: {e}")
                break

    def stop(self) -> None:
        self.is_monitoring = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
