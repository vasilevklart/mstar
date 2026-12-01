"""``PinnedStager`` copies raw bytes only into a destination of its own dtype
and layout; any other goes through the torch copy, which converts the dtype
and follows the destination's strides, instead of writing past it or
scrambling it."""
import numpy as np
import pytest
import torch

from mstar.utils.h2d import PinnedStager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the direct copy is CUDA's")


def test_a_matching_destination_gets_the_values():
    dst = torch.zeros(6, dtype=torch.int64, device="cuda")
    PinnedStager(torch.int64).copy_(dst, np.arange(4, dtype=np.int64), pad_value=-1)
    assert dst.tolist() == [0, 1, 2, 3, -1, -1]


def test_another_dtype_is_converted_not_overrun():
    # an int64 stager's 8-byte words would run past a 4-element int32 tensor
    buf = torch.full((8,), 7, dtype=torch.int32, device="cuda")
    dst = buf[:4]
    PinnedStager(torch.int64).copy_(dst, np.array([1, 2, 3, 4], dtype=np.int64))
    assert buf.tolist() == [1, 2, 3, 4, 7, 7, 7, 7]


def test_a_strided_destination_gets_its_own_elements():
    buf = torch.zeros(4, 2, dtype=torch.int64, device="cuda")
    PinnedStager(torch.int64).copy_(buf[:, 0], np.arange(1, 5, dtype=np.int64))
    assert buf.tolist() == [[1, 0], [2, 0], [3, 0], [4, 0]]


def test_more_values_than_the_destination_holds_are_refused():
    # the raw copy has no size check of its own, so it would write the rest
    # over whatever follows the destination
    buf = torch.zeros(16, dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError):
        PinnedStager(torch.int64).copy_(buf[:4], np.arange(1, 9, dtype=np.int64))
    assert buf.tolist() == [0] * 16


@pytest.mark.parametrize("side_stream", [False, True])
def test_a_segment_is_rewritten_only_after_its_queued_copies(side_stream):
    """Copies queued behind a sleeping GPU, past the ring's segments: a segment
    comes back only once the copies out of it ran, on a side stream and on the
    default one."""
    stager = PinnedStager(torch.int64, numel=1 << 16, depth=2)
    seg = stager._seg_numel  # one copy a segment
    dsts = [torch.full((seg,), -1, dtype=torch.int64, device="cuda") for _ in range(6)]
    stream = torch.cuda.Stream() if side_stream else torch.cuda.default_stream()
    stream.wait_stream(torch.cuda.default_stream())  # the fills first
    with torch.cuda.stream(stream):
        torch.cuda._sleep(50_000_000)
        for i, dst in enumerate(dsts):
            stager.copy_(dst, np.full(seg, i, dtype=np.int64))
    torch.cuda.synchronize()
    assert [int(d.unique().item()) for d in dsts] == list(range(6))


def test_a_segment_event_on_the_default_streams_raw_handle_waits_for_its_work():
    """The direct path keeps raw stream handles, and the legacy default stream's
    is 0: ``ExternalStream(0)`` is another stream, whose event would complete at
    once and free a segment that queued copies still read."""
    from mstar.utils import h2d

    stream = torch.cuda.default_stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(50_000_000)
        event = h2d._record_event((torch._C._cuda_getCurrentRawStream(0), 0))
        assert not event.query()
    torch.cuda.synchronize()
    assert event.query()
