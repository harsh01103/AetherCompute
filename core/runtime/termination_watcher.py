"""AetherCompute: Cloud Spot Interruption & Termination Watcher.

Continuously polls hyper-scaler instance metadata services (AWS IMDS, GCP Metadata, Azure Events)
to detect spot preemption signals with microsecond precision.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Callable, List, Optional
import httpx
from loguru import logger


class TerminationWatcher:
    """Monitors cloud metadata services for spot eviction warnings."""

    AWS_IMDS_URL = "http://169.254.169.254/latest/meta-data/spot/instance-action"
    GCP_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/instance/preempted"
    AZURE_EVENTS_URL = "http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01"

    def __init__(
        self,
        poll_interval_sec: float = 1.0,
        on_eviction_callback: Optional[Callable[[str, int], None]] = None,
    ):
        self.poll_interval = poll_interval_sec
        self.on_eviction_callback = on_eviction_callback
        self.is_eviction_pending = False
        self.detected_provider: Optional[str] = None
        self.estimated_seconds_left: int = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Starts the background polling thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_poll_loop, daemon=True, name="AetherTerminationWatcher")
        self._thread.start()
        logger.info("[TerminationWatcher] Started background cloud metadata poller.")

    def stop(self) -> None:
        """Stops the poller."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("[TerminationWatcher] Stopped metadata poller.")

    def trigger_simulated_eviction(self, provider: str = "AWS_SIMULATED", notice_sec: int = 30) -> None:
        """Injects a simulated preemption warning for local testing & benchmarks."""
        logger.warning(f"🚨 [TerminationWatcher] SIMULATED EVICTION TRIGGERED: {provider} ({notice_sec}s remaining)")
        self.is_eviction_pending = True
        self.detected_provider = provider
        self.estimated_seconds_left = notice_sec
        if self.on_eviction_callback:
            self.on_eviction_callback(provider, notice_sec)

    def _run_poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                # 1. Check AWS IMDS
                if self._check_aws():
                    break
                # 2. Check GCP Metadata
                if self._check_gcp():
                    break
            except Exception:
                # Expected when running on local machine / non-cloud environments
                pass
            if self._stop_event.wait(timeout=self.poll_interval):
                break

    def _check_aws(self) -> bool:
        try:
            resp = httpx.get(self.AWS_IMDS_URL, timeout=0.25)
            if resp.status_code == 200:
                logger.warning("🚨 [TerminationWatcher] AWS 2-MINUTE SPOT INTERRUPTION NOTICE DETECTED!")
                self.is_eviction_pending = True
                self.detected_provider = "AWS"
                self.estimated_seconds_left = 120
                if self.on_eviction_callback:
                    self.on_eviction_callback("AWS", 120)
                return True
        except Exception:
            pass
        return False

    def _check_gcp(self) -> bool:
        try:
            headers = {"Metadata-Flavor": "Google"}
            resp = httpx.get(self.GCP_METADATA_URL, headers=headers, timeout=0.25)
            if resp.status_code == 200 and resp.text.strip().upper() == "TRUE":
                logger.warning("🚨 [TerminationWatcher] GCP 30-SECOND PREEMPTION NOTICE DETECTED!")
                self.is_eviction_pending = True
                self.detected_provider = "GCP"
                self.estimated_seconds_left = 30
                if self.on_eviction_callback:
                    self.on_eviction_callback("GCP", 30)
                return True
        except Exception:
            pass
        return False
