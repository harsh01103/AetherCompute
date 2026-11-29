"""Unit tests for AetherCompute Runtime (Ring Buffer & Checkpointing)."""

import os
import shutil
import tempfile
import numpy as np
import pytest

from core.runtime.ring_buffer import NVMERingBuffer
from core.runtime.aether_wrapper import AetherSpotCheckpoint
from core.runtime.termination_watcher import TerminationWatcher


@pytest.fixture
def temp_ckpt_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_ring_buffer_atomic_save_and_load(temp_ckpt_dir):
    buffer = NVMERingBuffer(checkpoint_dir=temp_ckpt_dir, max_snapshots=2)

    state = {
        "weights": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "step": 10,
        "epoch": 1,
    }

    # Save
    meta = buffer.save_checkpoint_atomic("job-123", 1, 10, state)
    assert meta.step == 10
    assert os.path.exists(meta.file_path)
    assert not meta.file_path.endswith(".tmp")

    # Load
    loaded_state, loaded_meta = buffer.load_latest_checkpoint("job-123")
    assert loaded_state is not None
    assert loaded_state["step"] == 10
    np.testing.assert_array_equal(loaded_state["weights"], state["weights"])


def test_ring_buffer_rotates_oldest_snapshot(temp_ckpt_dir):
    buffer = NVMERingBuffer(checkpoint_dir=temp_ckpt_dir, max_snapshots=2)

    # Save 3 snapshots
    for s in [10, 20, 30]:
        buffer.save_checkpoint_atomic("job-rot", 1, s, {"step": s})

    snapshots = list(buffer.checkpoint_dir.glob("ckpt_job-rot_*.zst"))
    # Should only retain max_snapshots (2)
    assert len(snapshots) == 2

    # Latest should be step 30
    loaded_state, _ = buffer.load_latest_checkpoint("job-rot")
    assert loaded_state["step"] == 30


def test_aether_spot_checkpoint_step_and_resume(temp_ckpt_dir):
    model = {"w": np.array([0.5, -0.5], dtype=np.float32)}
    optimizer = {"momentum": np.array([0.01, 0.01], dtype=np.float32)}

    aether = AetherSpotCheckpoint(
        job_id="job-test-step",
        checkpoint_dir=temp_ckpt_dir,
        checkpoint_interval_steps=2,
        checkpoint_interval_sec=None,
        enable_watcher=False,
    )

    # Simulate 5 steps
    for step in range(1, 6):
        model["w"] += 0.1
        should_stop = aether.step(epoch=1, step=step, model=model, optimizer=optimizer)
        assert should_stop is False

    aether.close()

    # Now simulate resumption on a new node
    resumed_model = {"w": np.zeros(2, dtype=np.float32)}
    resumed_opt = {"momentum": np.zeros(2, dtype=np.float32)}

    new_aether = AetherSpotCheckpoint(
        job_id="job-test-step",
        checkpoint_dir=temp_ckpt_dir,
        enable_watcher=False,
    )

    epoch, next_step, _ = new_aether.resume_if_available(resumed_model, resumed_opt)

    # Should resume from step 4 or 5
    assert next_step in [5, 6]
    assert np.allclose(resumed_model["w"], model["w"], atol=0.2)

    new_aether.close()


def test_termination_watcher_triggers_eviction():
    eviction_events = []

    def callback(provider, notice_sec):
        eviction_events.append((provider, notice_sec))

    watcher = TerminationWatcher(poll_interval_sec=0.1, on_eviction_callback=callback)
    watcher.trigger_simulated_eviction("AWS_SPOT", 120)

    assert watcher.is_eviction_pending is True
    assert len(eviction_events) == 1
    assert eviction_events[0] == ("AWS_SPOT", 120)
