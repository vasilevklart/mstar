"""The n-gram repetition ban against transformers' ``NoRepeatNGramLogitsProcessor``
and Unlimited-OCR's windowed copy of it (``SlidingWindowNoRepeatNgramProcessor``
in its ``modeling_unlimitedocr.py``): the kernel on random sequences, then a
sampler resource step by step on a toy model that loops, eagerly and replayed
from captured graphs, prompts included.

The CPU tests cover the plumbing: refusals, the scalar rows, a request's
sequence in its ring, and its prompt folded in order.
"""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("triton")

import torch  # noqa: E402

from mstar.engine.resources import (  # noqa: E402
    BucketKey,
    SamplerStep,
    SamplingReqConfig,
    SlotLease,
    StepContext,
)
from mstar.engine.resources.base import CachedPrefix  # noqa: E402
from mstar.engine.resources.sampler.config import SamplerSpec  # noqa: E402
from mstar.engine.resources.sampler.ngram import NGramRows, address_of, ban_ngrams, unban_ngrams  # noqa: E402
from mstar.engine.resources.sampler.resource import SamplerResource  # noqa: E402
from mstar.engine.resources.sampler.utils import SamplerBuffers, SamplingConfig, TokenHistory  # noqa: E402

CPU = torch.device("cpu")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the ban's kernels need CUDA")


# ── references ──────────────────────────────────────────────────────────


def hf_banned(seq: list[int], n: int, vocab: int) -> set[int]:
    """transformers' ``NoRepeatNGramLogitsProcessor`` on one sequence."""
    from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor

    out = NoRepeatNGramLogitsProcessor(n)(torch.tensor([seq]), torch.zeros(1, vocab))
    return set(torch.nonzero(out[0] == float("-inf")).flatten().tolist())


def windowed_banned(seq: list[int], n: int, window: int, exempt=()) -> set[int]:
    """Unlimited-OCR's ``SlidingWindowNoRepeatNgramProcessor`` on one sequence:
    the n-grams starting inside its last ``window`` tokens."""
    if n == 0 or len(seq) < n:
        return set()
    prefix = tuple(seq[len(seq) - (n - 1):])
    starts = range(max(0, len(seq) - window), len(seq) - n + 1)
    return {seq[i + n - 1] for i in starts if tuple(seq[i:i + n - 1]) == prefix} - set(exempt)


def reference_banned(seq, n, window, history, exempt=()) -> set[int]:
    """What M*'s ban bans: HF's over the last ``history`` tokens, or Unlimited-OCR's over ``window``."""
    return windowed_banned(seq, n, min(window or history, history), exempt)


def _rows(seqs, sizes, windows, history, device, exempt=None) -> tuple[NGramRows, torch.Tensor]:
    """``NGramRows`` over ``seqs`` as `TokenHistory` rows (a ring, then the
    length) at slots 1.., behind a blank scratch row 0; and those rows."""
    table = torch.full((len(seqs) + 1, history + 1), -1, dtype=torch.int32)
    table[0, history] = 0
    for r, seq in enumerate(seqs, start=1):
        for p in range(max(0, len(seq) - history), len(seq)):
            table[r, p % history] = seq[p]
        table[r, history] = len(seq)
    table = table.to(device)
    return NGramRows(
        base=address_of(table), history=history,
        index=torch.arange(1, len(seqs) + 1, device=device),
        size=torch.tensor(sizes, dtype=torch.int32, device=device),
        window=torch.tensor(windows, dtype=torch.int32, device=device),
        exempt=None if exempt is None else torch.tensor(exempt, dtype=torch.long, device=device),
    ), table


def _ring_sequence(row: torch.Tensor) -> list[int]:
    """A `TokenHistory` row's last ``min(length, H)`` tokens, oldest first."""
    history, count = row.shape[-1] - 1, int(row[-1])
    return [int(row[p % history]) for p in range(max(0, count - history), count)]


def _lengths(hist: TokenHistory, rids) -> list[int]:
    return [hist.length(rid) for rid in rids]


# ── CPU: plumbing ───────────────────────────────────────────────────────


def _resource(**kwargs) -> SamplerResource:
    return SamplerResource(vocab_size=None, enable_repetition_penalty=True, device=CPU, **kwargs)


@pytest.mark.parametrize("cfg, history, match", [
    (dict(no_repeat_ngram_size=3), 0, "no_repeat_ngram_history=0"),
    (dict(no_repeat_ngram_size=3, no_repeat_ngram_window_size=64), 32, "no_repeat_ngram_history=32"),
    (dict(no_repeat_ngram_size=40), 32, "no_repeat_ngram_history=32"),
    (dict(no_repeat_ngram_size=-1), 32, ">= 0"),
    (dict(no_repeat_ngram_size=3, no_repeat_ngram_window_size=-2), 32, ">= 0"),
    (dict(no_repeat_ngram_size=3), 32, "CUDA-only"),
])
def test_ingest_refuses_what_the_node_cannot_ban(cfg, history, match):
    res = _resource(no_repeat_ngram_history=history)
    with pytest.raises(ValueError, match=match):
        res.ingest_request("r", SamplingReqConfig(**cfg))
    assert "r" not in res._sampler._sampling_config and "r" not in res._ngram_rids
    if res._ngram is not None:
        assert "r" not in res._ngram._rid_to_slot


def test_validate_refuses_before_admission():
    spec = SamplerSpec(resource_key="s", nodes={"LLM"}, vocab_size=None, no_repeat_ngram_history=16)
    SamplingReqConfig(no_repeat_ngram_size=3, no_repeat_ngram_window_size=16).validate(spec)
    SamplingReqConfig(no_repeat_ngram_window_size=99).validate(spec)  # no ban: the window is inert
    with pytest.raises(ValueError, match="at most 16"):
        SamplingReqConfig(no_repeat_ngram_size=3, no_repeat_ngram_window_size=17).validate(spec)
    with pytest.raises(ValueError, match="no n-gram ban"):
        SamplingReqConfig(no_repeat_ngram_size=3).validate(
            SamplerSpec(resource_key="s", nodes={"LLM"}, vocab_size=None),
        )
    with pytest.raises(ValueError, match="no_repeat_ngram_size must be an integer >= 0"):
        SamplingReqConfig(no_repeat_ngram_size=-1).validate()


def test_a_deployment_turns_the_ban_on_in_its_resources_block():
    spec = SamplerSpec(resource_key="s", nodes={"LLM"}, vocab_size=None)
    spec.apply_yaml_overrides(no_repeat_ngram_history=256)
    assert spec.no_repeat_ngram_history == 256
    with pytest.raises(ValueError, match="no_repeat_ngram_history"):
        spec.apply_yaml_overrides(no_repeat_ngram_history=-1)
    res = SamplerResource.build(
        SamplerSpec(resource_key="s", nodes={"LLM"}, vocab_size=None, no_repeat_ngram_history=64,
                    no_repeat_ngram_exempt_ids=(9, 5, 9)),
        SimpleNamespace(device=CPU, joint_comm_group=None),
    )
    assert res._ngram.history == 64 and res._ngram_exempt.tolist() == [5, 9]


def test_a_node_without_the_ban_builds_nothing_for_it():
    res = _resource()
    assert res._ngram is None and res._sampler.ngram is None
    bufs = SamplerBuffers.allocate(max_batch_size=4, device=CPU)
    assert bufs.slice_for_bs(2)["ngram"] is None
    assert not {"ngram_size", "ngram_window"} & {f.name for f in bufs.scalar_fields}


def test_the_scalar_rows_carry_n_and_the_window():
    bufs = SamplerBuffers.allocate(max_batch_size=4, device=CPU, ngram=TokenHistory(16, CPU))
    bufs._write_master_row(1, SamplingConfig(no_repeat_ngram_size=3, no_repeat_ngram_window_size=8))
    assert (bufs.ngram_size.master[1], bufs.ngram_window.master[1]) == (3, 8)
    assert (bufs.ngram_size.master[0], bufs.ngram_window.master[0]) == (0, 0)  # the trash row bans nothing
    rows = bufs.slice_for_bs(2)["ngram"]
    assert rows.history == 16 and rows.index.shape == (2,) and int(rows.base) == bufs.ngram.rows.data_ptr()


def test_a_sequence_keeps_its_last_tokens_in_order():
    hist = TokenHistory(history=4, device=CPU, capacity=2)
    hist.register("a")
    hist.extend("a", torch.tensor([1, 2, 3]))
    hist.extend("a", torch.tensor([4, 5, 6]))
    assert hist.length("a") == 6 and hist.sequence("a") == [3, 4, 5, 6]
    hist.extend("a", torch.arange(10, 19))  # longer than the ring: its last 4 land in place
    assert hist.length("a") == 15 and hist.sequence("a") == [15, 16, 17, 18]
    hist.extend("nobody", torch.tensor([1]))  # an unregistered request keeps nothing
    hist.register("c")
    hist.register("d")  # grows past the initial capacity, keeping a's row
    assert hist.sequence("a") == [15, 16, 17, 18] and hist.rows.shape[0] > 3
    assert int(hist.base) == hist.rows.data_ptr()  # where the kernels look next
    hist.unregister("a")
    hist.register("b")  # a's slot, from an empty sequence
    assert hist._rid_to_slot["b"] == 1 and _lengths(hist, ["b", "c", "d"]) == [0, 0, 0]
    assert 0 not in hist._rid_to_slot.values() and hist.length("nobody") == 0  # the scratch row


def test_a_step_index_sends_dropped_draws_and_padding_to_scratch():
    """A step's index row: each banning row's slot, the scratch row 0 for
    padding, for a request that doesn't ban, and for a draw the step drops."""
    hist = TokenHistory(history=4, device=CPU)
    hist.allocate_step_buffers(8)
    for rid in ("a", "b"):
        hist.register(rid)
    a, b = hist._rid_to_slot["a"], hist._rid_to_slot["b"]
    hist.stage(["a", "plain", "b"], padded_bs=5, kept=frozenset({"a", "plain"}))
    assert hist.step_index[:5].tolist() == [a, 0, 0, 0, 0]
    hist.stage(["a", "b"], padded_bs=4)
    assert hist.step_index[:4].tolist() == [a, b, 0, 0]
    assert hist.index_for(["b", "a"], kept=frozenset({"b"})).tolist() == [b, 0]


def _banning(**spec) -> SamplerResource:
    res = _resource(no_repeat_ngram_history=16, **spec)
    res._sampler.device = torch.device("cuda")  # past the CUDA-only refusal; the plan runs on the host
    return res


def test_the_prompt_joins_in_order_and_a_rebuild_adds_nothing():
    res = _banning()
    res.ingest_request("a", SamplingReqConfig(no_repeat_ngram_size=3))
    res.ingest_request("plain", SamplingReqConfig())
    assert res._ngram_rids == {"a"} and "plain" not in res._ngram._rid_to_slot
    # prefix-cache hits: a first walk served whole, and the first token of the next one
    res.apply_cached_prefix(
        "a", "LLM", "prefill_text", SimpleNamespace(input_ids=torch.tensor([1, 2])), CachedPrefix("main", 2, 2),
    )
    inputs = SimpleNamespace(input_ids=torch.tensor([3, 4, 5]))
    res.apply_cached_prefix("a", "LLM", "prefill", inputs, CachedPrefix("main", 1, 3))
    step = SamplerStep(prefill_tracked_tokens={"a": torch.tensor([4, 5]), "plain": torch.tensor([7])})
    res.plan(step, StepContext(request_ids=("a", "plain"), graph_walk="prefill", slot=0, capture=False))
    assert res._ngram_this_step
    assert res._ngram.sequence("a") == [1, 2, 3, 4, 5]
    # a rebuild re-prefills what the sequence already holds
    res.plan(
        SamplerStep(prefill_tracked_tokens={"a": torch.tensor([1, 2, 3, 4, 5, 6])}),
        StepContext(request_ids=("a",), graph_walk="prefill", slot=0, capture=False, rebuild_rids=frozenset({"a"})),
    )
    assert _lengths(res._ngram, ["a"]) == [5]
    # a step of no banning request runs none of it
    res.plan(SamplerStep(), StepContext(request_ids=("plain",), graph_walk="decode", slot=0, capture=False))
    assert not res._ngram_this_step
    res.remove_request("a")
    assert not res._ngram_rids and "a" not in res._ngram._rid_to_slot


def test_a_sampler_of_several_draws_a_step_refuses_the_ban():
    """Each draw would join the sequence as a token of its own."""
    from mstar.engine.state import Sampler, SampleSettings
    from mstar.engine.state.adapters import sampling_configs

    sampler = Sampler("s", nodes={"cp"}, vocab_size=8, draws=2, ngram_history=16)
    with pytest.raises(ValueError, match="draws is 2"):
        sampling_configs({"s": SampleSettings(no_repeat_ngram_size=3)}, [sampler])
    one = Sampler("s", nodes={"cp"}, vocab_size=8, ngram_history=16)
    assert sampling_configs({"s": SampleSettings(no_repeat_ngram_size=3)}, [one])["s"].no_repeat_ngram_size == 3


def test_defaults_that_ban_give_the_sampler_room_for_them(tmp_path):
    from mstar.model.components.request_kwargs import NGRAM_HISTORY, ngram_history, sampler_capabilities
    from mstar.model.utils import load_generation_defaults

    # Unlimited-OCR's generation_config.json
    (tmp_path / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 0, "eos_token_id": 1, "no_repeat_ngram_size": 35,
        "no_repeat_ngram_window_size": 128, "max_new_tokens": 32768,
    }))
    defaults = load_generation_defaults(tmp_path)
    assert (defaults["no_repeat_ngram_size"], defaults["no_repeat_ngram_window_size"]) == (35, 128)
    assert sampler_capabilities(defaults)["no_repeat_ngram_history"] == NGRAM_HISTORY
    assert ngram_history({"no_repeat_ngram_size": 3, "no_repeat_ngram_window_size": 4096}) == 4096
    assert ngram_history({"temperature": 0.0}) == 0


# ── GPU: the kernel against the references ──────────────────────────────


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("exempt", [None, (0, 37)])
def test_the_kernel_bans_what_transformers_bans(dtype, exempt):
    """Random sequences over a few ids, so n-grams repeat; n from 1 to 6, with and
    without a window, some longer than the ring. The logits it didn't ban stay as
    they were, and the unban restores every bit and appends the drawn token."""
    pytest.importorskip("transformers")
    dev, vocab, history = torch.device("cuda"), 300, 64
    rng = random.Random(0)
    checked_hf = 0
    for _ in range(40):
        seqs, sizes, windows = [], [], []
        for _ in range(8):
            alphabet = rng.randint(2, 5)
            seqs.append([rng.randrange(alphabet) * 37 % vocab for _ in range(rng.randint(0, 150))])
            sizes.append(rng.choice([0, 1, 2, 3, 4, 6]))
            windows.append(rng.choice([0, 0, 5, 8, 20, history]))
        rows, table = _rows(seqs, sizes, windows, history, dev, exempt)
        logits = torch.randn(len(seqs), vocab, device=dev).to(dtype)
        before = logits.clone()
        ban = ban_ngrams(logits, rows)
        for r, seq in enumerate(seqs):
            want = reference_banned(seq, sizes[r], windows[r], history, exempt or ())
            if sizes[r] and not windows[r] and 0 < len(seq) <= history:
                # the reference is HF's own here
                assert want == hf_banned(seq, sizes[r], vocab) - set(exempt or ())
                checked_hf += 1
            got = set(torch.nonzero(logits[r] == float("-inf")).flatten().tolist())
            assert got == want, (seq, sizes[r], windows[r])
        assert torch.equal(torch.where(logits == float("-inf"), before, logits), before)
        drawn = torch.randint(0, vocab, (len(seqs),), device=dev)
        unban_ngrams(logits, ban, rows, drawn)
        assert torch.equal(logits, before)
        for r, seq in enumerate(seqs):
            # a row that bans takes its draw; one that doesn't takes none
            row = table[r + 1].cpu()
            grew = sizes[r] > 0
            assert int(row[-1]) == len(seq) + grew
            if grew:
                assert _ring_sequence(row)[-1] == int(drawn[r])
        # nor does a banning row whose draw the step drops: its index is the scratch row
        rows.index[0], rows.size[0] = 0, 3
        ban = ban_ngrams(logits, rows)
        unban_ngrams(logits, ban, rows, drawn)
        assert int(table[0, -1]) == 0 and torch.equal(logits, before)
    assert checked_hf > 20


@needs_cuda
def test_a_long_ngram_over_the_ocr_window():
    """Unlimited-OCR's setting, n 35 over 128 tokens, on a sequence stuck in a
    period-12 loop: the loop's next token is banned, and only it."""
    dev, vocab, history = torch.device("cuda"), 1000, 1024
    loop = list(range(500, 512))
    seq = list(range(200, 260)) + loop * 15
    rows, _table = _rows([seq, seq], [35, 35], [128, 0], history, dev)
    logits = torch.zeros(2, vocab, device=dev)
    ban_ngrams(logits, rows)
    want = windowed_banned(seq, 35, 128)
    assert want == {loop[len(seq) % 12]}
    for r in range(2):
        assert set(torch.nonzero(logits[r] == float("-inf")).flatten().tolist()) == want


@needs_cuda
@pytest.mark.parametrize("on_device", [False, True])
def test_the_prompt_joins_the_ring_on_the_gpu(on_device):
    """`extend`'s kernel, from host tokens (through the pinned arena) or device
    ones, with spans shorter and longer than the ring."""
    dev = torch.device("cuda")
    hist = TokenHistory(history=8, device=dev)
    hist.register("a")
    seq = []
    for span in ([1, 2, 3], list(range(10, 23)), [4, 5]):
        tokens = torch.tensor(span)
        hist.extend("a", tokens.to(dev) if on_device else tokens)
        seq += span
        assert hist.length("a") == len(seq) and hist.sequence("a") == seq[-8:]


@needs_cuda
def test_a_prompt_id_past_the_logits_bans_nothing():
    """A placeholder id the head doesn't score (an image pad past a sliced vocabulary)."""
    dev, vocab = torch.device("cuda"), 1000
    seq = [7, 5000, 7, 5000, 7]
    rows, _table = _rows([seq], [2], [0], 64, dev)
    logits = torch.zeros(1, vocab, device=dev)
    ban = ban_ngrams(logits, rows)
    assert not torch.isinf(logits).any() and int(ban.ends[0]) == 4
    assert (ban.ids[0, :4] == -1).all()


# ── GPU: the resource, eager and captured, on a looping toy model ───────


CYCLE = list(range(100, 107))


def _cycles(seq: list[int]) -> bool:
    """Whether each token of ``seq`` is the one after the last in ``CYCLE``."""
    return all(
        a in CYCLE and b == CYCLE[(CYCLE.index(a) + 1) % len(CYCLE)] for a, b in zip(seq, seq[1:], strict=False)
    )


def _toy_logits(seqs: list[list[int]], vocab: int, device) -> torch.Tensor:
    """Each row's logits as a function of its sequence alone: noise seeded by the
    sequence's length and last token, and a large bonus on the cycle's next id,
    so a greedy decode goes round ``CYCLE`` forever unless banned."""
    rows = []
    for seq in seqs:
        last = seq[-1] if seq else 0
        g = torch.Generator().manual_seed(len(seq) * 7919 + last)
        x = torch.randn(vocab, generator=g)
        nxt = CYCLE[(CYCLE.index(last) + 1) % len(CYCLE)] if last in CYCLE else CYCLE[0]
        x[nxt] += 8.0
        rows.append(x)
    return torch.stack(rows).to(device)


class _Row:
    def __init__(self, n, window, prompt, temperature=0.0):
        self.n, self.window, self.temperature = n, window, temperature
        self.seq = list(prompt)

    def config(self) -> SamplingReqConfig:
        return SamplingReqConfig(
            temperature=self.temperature, top_p=1.0, no_repeat_ngram_size=self.n,
            no_repeat_ngram_window_size=self.window,
        )


HISTORY = 128


def _check(rows, rids, logits, tokens, step):
    """Greedy rows take the argmax after the reference's ban; sampled rows draw no banned id."""
    for i, rid in enumerate(rids):
        row = rows[rid]
        banned = reference_banned(row.seq, row.n, row.window, HISTORY)
        if row.temperature == 0:
            x = logits[i].float().cpu().clone()
            x[list(banned)] = float("-inf")
            assert tokens[i] == int(x.argmax()), (step, rid, sorted(banned))
        else:
            assert tokens[i] not in banned, (step, rid)


def _ctx(rids, lease=None, **kw) -> StepContext:
    return StepContext(request_ids=tuple(rids), graph_walk="decode", slot=0, capture=False, slot_lease=lease, **kw)


def _resource_on(dev) -> SamplerResource:
    res = SamplerResource(vocab_size=None, enable_repetition_penalty=False, device=dev,
                          no_repeat_ngram_history=HISTORY)
    res.resource_key = "sampler"
    return res


def _prefill(res, rows, rids, vocab, dev, chunked=None):
    """One eager prefill step of ``rids``' prompts; ``chunked`` sends only its
    first half here, mid-prefill (its draw dropped), and the rest in a second step."""
    held = {}
    tracked = {}
    for rid in rids:
        prompt = rows[rid].seq
        if rid == chunked:
            half = len(prompt) // 2
            tracked[rid], held[rid] = torch.tensor(prompt[:half]), torch.tensor(prompt[half:])
        else:
            tracked[rid] = torch.tensor(prompt)
    ctx = _ctx(rids, chunk_tokens_after={chunked: len(held[chunked])} if chunked else {})
    step = SamplerStep(apply_penalty=False, prefill_tracked_tokens=tracked)
    res.plan(step, ctx)
    seqs = [rows[r].seq[:len(tracked[r])] for r in rids]
    logits = _toy_logits(seqs, vocab, dev)
    tokens = res.sample(list(rids), logits).tolist()
    res.commit(step, ctx)
    for i, rid in enumerate(rids):
        if rid == chunked:
            continue
        _check(rows, [rid], logits[i:i + 1], tokens[i:i + 1], "prefill")
        rows[rid].seq.append(tokens[i])
    if chunked:
        step = SamplerStep(apply_penalty=False, prefill_tracked_tokens={chunked: held[chunked]})
        res.plan(step, _ctx([chunked]))
        logits = _toy_logits([rows[chunked].seq], vocab, dev)
        tokens = res.sample([chunked], logits).tolist()
        res.commit(step, _ctx([chunked]))
        _check(rows, [chunked], logits, tokens, "prefill-2")
        rows[chunked].seq.append(tokens[0])


def _toy_rows() -> dict[str, _Row]:
    lead = [5, 6, 7, *CYCLE, *CYCLE[:3]]  # the prompt already holds a turn of the cycle
    return {
        "hf": _Row(3, 0, lead),                      # HF's processor, whole sequence
        "ocr": _Row(4, 16, [9, *CYCLE[:2]]),         # Unlimited-OCR's, a window
        "pair": _Row(2, 0, lead[:5]),
        "free": _Row(0, 0, [1, 2]),                  # no ban: cycles forever
        "sampled": _Row(3, 0, lead, temperature=0.9),
    }


STEPS = 40


@needs_cuda
@pytest.mark.parametrize("vocab", [2048, 32000])  # the one-kernel draw, and FlashInfer's
def test_eager_steps_ban_what_transformers_bans(vocab):
    pytest.importorskip("flashinfer")
    dev = torch.device("cuda")
    res = _resource_on(dev)
    rows = _toy_rows()
    rids = list(rows)
    for rid in rids:
        res.ingest_request(rid, rows[rid].config())
    _prefill(res, rows, rids, vocab, dev, chunked="pair")
    step = SamplerStep(apply_penalty=False)
    for n in range(STEPS):
        res.plan(step, _ctx(rids))
        logits = _toy_logits([rows[r].seq for r in rids], vocab, dev)
        tokens = res.sample(rids, logits).tolist()
        res.commit(step, _ctx(rids))
        _check(rows, rids, logits, tokens, n)
        for rid, tok in zip(rids, tokens, strict=True):
            rows[rid].seq.append(tok)
    assert _cycles(rows["free"].seq[-14:])
    assert not _cycles(rows["hf"].seq[-14:])  # the ban broke its loop
    banning = ["hf", "ocr", "pair", "sampled"]
    assert _lengths(res._ngram, banning) == [len(rows[r].seq) for r in banning]
    assert res._ngram.length("free") == 0  # the scratch row: dropped draws and non-banning rows left it be


@needs_cuda
@pytest.mark.parametrize("lean", [False, True], ids=["full", "lean"])
def test_captured_steps_ban_what_transformers_bans(lean):
    """Buckets of 8 holding 4-5 real rows, double-buffered over two slots, each
    step pre-planned and promoted as the async worker runs it; with ``lean`` the
    all-greedy argmax step. A row is swapped mid-run for a fresh request, which
    must start from its own prompt in the reused slot, while enough requests
    queue to grow the rows the graphs were captured over."""
    pytest.importorskip("flashinfer")
    dev, vocab, bs = torch.device("cuda"), 32000, 8
    res = _resource_on(dev)
    res.build_accelerator_graph_buffers([SimpleNamespace(slot=0), SimpleNamespace(slot=1)], max_bs=bs, max_seq_len=1)
    rows = _toy_rows()
    if lean:
        del rows["sampled"]
    live = list(rows)
    for rid in live:
        res.ingest_request(rid, rows[rid].config())
    _prefill(res, rows, live, vocab, dev, chunked="ocr")
    leanset = frozenset({"sampler"}) if lean else frozenset()
    step = SamplerStep(apply_penalty=False)
    bucket = BucketKey(graph_walk="decode", bs=bs, num_tokens=bs)
    leases = [SlotLease(slot=i, bucket=bucket) for i in range(2)]
    # captured on padding rows, as the engine captures: a warmup runs the step,
    # which appends its draws to the rows it is staged for
    padded = [f"__pad{i}__" for i in range(bs)]

    static = torch.zeros(bs, vocab, device=dev)
    graphs, outs = [], []
    for lease in leases:
        res.plan(step, _ctx(padded, lease, lean=leanset))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            res.sample(padded, static)  # warmup: autotune, lazy init
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs.append(res.sample(padded, static))
        graphs.append(graph)

    for n in range(STEPS):
        if n == 15:  # the new request reuses the freed slot, from its own prompt
            res.remove_request("pair")
            rows["fresh"] = _Row(3, 0, [*CYCLE, *CYCLE[:2]])
            res.ingest_request("fresh", rows["fresh"].config())
            captured_over = res._ngram.rows.data_ptr()
            for k in range(64):
                res.ingest_request(f"queued{k}", SamplingReqConfig(no_repeat_ngram_size=3))
            live[live.index("pair")] = "fresh"
            _prefill(res, rows, ["fresh"], vocab, dev)
            assert res._ngram.rows.data_ptr() != captured_over  # grown; the replays follow
            continue
        i = n % 2
        res.plan(step, _ctx(live, leases[i], lean=leanset, is_preplan=True))
        res.plan(step, _ctx(live, leases[i], lean=leanset))  # promotes the pre-plan
        seqs = [rows[r].seq for r in live]
        logits = _toy_logits(seqs, vocab, dev)
        static.zero_()
        static[:len(live)].copy_(logits)
        graphs[i].replay()
        if n == 25:  # more queue while the replay is in flight: the rows grow behind it
            grown_from = res._ngram.rows.data_ptr()
            for k in range(64, 192):
                res.ingest_request(f"queued{k}", SamplingReqConfig(no_repeat_ngram_size=3))
            res._ngram._sync_device()  # as the next step's `stage` would, before this one's read
            assert res._ngram.rows.data_ptr() != grown_from
        tokens = outs[i][:len(live)].tolist()
        res.commit(step, _ctx(live, leases[i], lean=leanset))
        _check(rows, live, logits, tokens, n)
        # the replay left the static logits as they were
        assert torch.equal(static[:len(live)], logits)
        for rid, tok in zip(live, tokens, strict=True):
            rows[rid].seq.append(tok)
    banning = [r for r in live if rows[r].n]
    assert _lengths(res._ngram, banning) == [len(rows[r].seq) for r in banning]
    assert res._ngram.length("free") == 0  # the scratch row: padding and the free row left it be
    assert _cycles(rows["free"].seq[-14:]) and not _cycles(rows["hf"].seq[-14:])
    # a step none of whose rows ban stages no index row: the last one's slots
    # stay in it, and the rows' n of 0 keeps them from banning or appending
    res.plan(step, _ctx(["free"], leases[0], lean=leanset, is_preplan=True))
    res.plan(step, _ctx(["free"], leases[0], lean=leanset))
    assert not res._ngram_this_step
    logits = _toy_logits([rows["free"].seq], vocab, dev)
    static.zero_()
    static[:1].copy_(logits)
    graphs[0].replay()
    res.commit(step, _ctx(["free"], leases[0], lean=leanset))
    assert int(outs[0][0]) == int(logits[0].argmax())
    assert _lengths(res._ngram, banning) == [len(rows[r].seq) for r in banning]


@needs_cuda
def test_raw_logprobs_read_the_logits_before_the_ban():
    pytest.importorskip("flashinfer")
    dev, vocab = torch.device("cuda"), 32000
    res = SamplerResource(vocab_size=None, enable_repetition_penalty=False, device=dev,
                          no_repeat_ngram_history=HISTORY, enable_logprobs=True)
    seq = [*CYCLE, *CYCLE[:2]]
    res.ingest_request("a", SamplingReqConfig(temperature=0.0, no_repeat_ngram_size=3, return_logprobs=True))
    step = SamplerStep(apply_penalty=False, prefill_tracked_tokens={"a": torch.tensor(seq)})
    res.plan(step, _ctx(["a"]))
    logits = _toy_logits([seq], vocab, dev)
    token = res.sample(["a"], logits)
    assert int(token) != CYCLE[2]  # banned: (100, 101) -> 102 is in the prompt
    want = torch.log_softmax(logits.float(), dim=-1)[0, int(token)]
    torch.testing.assert_close(res.step_host_rows()["sampled_logprob"][0], want, rtol=1e-4, atol=1e-4)
