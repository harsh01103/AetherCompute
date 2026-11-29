"""Unit tests for FastStateSerializer (Zstandard compression round-trip)."""

import numpy as np
import pytest
from core.checkpoint_streamer.serializer import FastStateSerializer


def test_serializer_roundtrip_with_large_tensors():
    serializer = FastStateSerializer(compression_level=3)

    # Simulate realistic multi-layer neural network state dict (weights + optimizer moments)
    state_dict = {
        "transformer.layer.0.attn.q_weight": np.random.randn(1024, 1024).astype(np.float32),
        "transformer.layer.0.attn.k_weight": np.random.randn(1024, 1024).astype(np.float32),
        "optimizer.exp_avg.0": np.random.randn(1024, 1024).astype(np.float32),
        "optimizer.exp_avg_sq.0": np.random.randn(1024, 1024).astype(np.float32),
        "epoch": 12,
        "step": 4500,
        "loss": 0.3421,
    }

    # Compress
    header, compressed_bytes, elapsed = serializer.serialize_and_compress(
        job_id="test-job-llama-8b",
        epoch=12,
        step=4500,
        state_dict=state_dict,
    )

    assert header.job_id == "test-job-llama-8b"
    assert header.total_uncompressed_bytes > len(compressed_bytes)
    assert len(compressed_bytes) > 0

    # Decompress and verify identity
    rehydrated = serializer.decompress_and_deserialize(header, compressed_bytes)

    assert rehydrated["epoch"] == 12
    assert rehydrated["step"] == 4500
    assert rehydrated["loss"] == 0.3421
    np.testing.assert_allclose(
        rehydrated["transformer.layer.0.attn.q_weight"],
        state_dict["transformer.layer.0.attn.q_weight"],
    )


def test_chunking_payload():
    serializer = FastStateSerializer(chunk_size_bytes=1024)
    data = b"X" * 3500  # Should yield 4 chunks (1024, 1024, 1024, 428)
    chunks = list(serializer.chunk_payload(data))
    assert len(chunks) == 4
    assert chunks[0][2] is False
    assert chunks[-1][2] is True
    reassembled = b"".join(c[1] for c in chunks)
    assert reassembled == data


@pytest.mark.asyncio
async def test_network_streaming_roundtrip():
    from core.checkpoint_streamer.transport import StateReceiverServer, StateSenderClient

    received_events = []

    def on_state(header, state):
        received_events.append((header, state))

    server = StateReceiverServer(host="127.0.0.1", port=8599, on_state_received=on_state)
    await server.start()

    serializer = FastStateSerializer(compression_level=1)
    state_to_send = {
        "model_weight": np.array([10.5, 20.5, 30.5], dtype=np.float32),
        "step": 999,
    }

    header, comp_bytes, _ = serializer.serialize_and_compress(
        job_id="network-test-job",
        epoch=1,
        step=999,
        state_dict=state_to_send,
    )

    client = StateSenderClient(target_host="127.0.0.1", target_port=8599)
    success = await client.send_state(header, comp_bytes, serializer)

    assert success is True
    assert len(received_events) == 1
    assert server.last_received_state["step"] == 999
    np.testing.assert_allclose(server.last_received_state["model_weight"], state_to_send["model_weight"])

    await server.stop()
