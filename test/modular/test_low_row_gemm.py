"""The few-row GEMM a module opts in to (``mstar.utils.low_row_gemm``): which calls take it, on
CPU with a stand-in, and on a Blackwell GPU FlashInfer's kernels against an fp32 product."""

from __future__ import annotations

import importlib
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

from mstar.distributed.communication import CommGroup
from mstar.model.components.distributed.linear import ColumnParallelLinear, RowParallelLinear
from mstar.model.components.mla import StackedLinear
from mstar.model.components.quant_linear import LinearFormat, LinearSelection, quantize_linears
from mstar.utils import low_row_gemm

HIDDEN, OUT = 128, 48

_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="the kernels run on sm_100 and sm_103",
)


def _modules(**kwargs):
    torch.manual_seed(0)
    group = CommGroup.trivial()
    modules = (
        ColumnParallelLinear(group, HIDDEN, OUT, gather_output=False, **kwargs),
        RowParallelLinear(group, HIDDEN, OUT, input_is_parallel=True, reduce_results=True, **kwargs),
    )
    for module in modules:
        torch.nn.init.normal_(module.weight, std=0.02)
    return modules


@pytest.fixture
def calls(monkeypatch):
    """The rows of each call the kernels would have taken."""
    rows = []

    def gemm(x, weight):
        rows.append(x.shape[0])
        return F.linear(x, weight)

    monkeypatch.setattr(low_row_gemm, "unavailable", lambda weight: None)
    monkeypatch.setattr(low_row_gemm, "start", lambda weight: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.ops.mstar, "low_row_gemm", gemm)
    return rows


def test_a_module_takes_the_kernels_only_once_told_to_and_for_few_rows(calls):
    modules = (*_modules(bias=False), StackedLinear(torch.randn(16, HIDDEN)))
    few, many = torch.randn(low_row_gemm.MAX_ROWS, HIDDEN), torch.randn(low_row_gemm.MAX_ROWS + 1, HIDDEN)
    want = [module(few) for module in modules]
    assert calls == []
    assert low_row_gemm.take(modules) == len(modules)
    for module, before in zip(modules, want, strict=True):
        assert torch.equal(module(few), before)
        module(many)
    assert calls == [low_row_gemm.MAX_ROWS] * len(modules)


def test_a_bias_or_a_batch_dimension_keeps_the_plain_gemm(calls):
    biased, plain = _modules(bias=True)[0], _modules(bias=False)[0]
    low_row_gemm.take([biased, plain])
    biased(torch.randn(2, HIDDEN))
    plain(torch.randn(2, 3, HIDDEN))
    assert calls == []


def test_no_rows_or_another_dtype_keep_the_plain_gemm(calls):
    module = _modules(bias=False)[0]
    low_row_gemm.take([module])
    assert module(torch.empty(0, HIDDEN)).shape == (0, OUT)
    with pytest.raises(RuntimeError, match="dtype"):
        module(torch.randn(2, HIDDEN, dtype=torch.float64))
    assert calls == []


@pytest.mark.parametrize("rows, start, weight_start", [(0, 0, 0), (1, 1, 0), (3, 1, 0), (3, 0, 1)])
def test_the_op_multiplies_what_the_kernels_cannot_address(rows, start, weight_start):
    """No FlashInfer here: an empty batch, or an operand that starts between two 32-byte marks, stays on F.linear."""
    x = torch.randn(rows * HIDDEN + 1)[start:start + rows * HIDDEN].view(rows, HIDDEN)
    weight = torch.randn(OUT * HIDDEN + 1)[weight_start:weight_start + OUT * HIDDEN].view(OUT, HIDDEN)
    assert x.is_contiguous() and weight.is_contiguous()
    assert torch.equal(low_row_gemm.linear(x, weight, low_row=True), F.linear(x, weight))


class _Halves(LinearFormat):
    """A format that keeps no buffer named ``weight``."""

    name, buffers = "halves", ("packed",)

    def quantize_weight(self, weight, input_amax):
        return {"packed": weight / 2}

    def linear(self, x, packed):
        return 2 * F.linear(x, packed)


def test_a_module_without_a_plain_weight_is_passed_over(calls):
    plain, quantized = _modules(bias=False)
    x = torch.randn(2, HIDDEN)
    want = quantized(x)
    quantize_linears(nn.ModuleList([quantized]), LinearSelection(_Halves(), ("0",), (None,)))
    assert not hasattr(quantized, "weight")
    assert low_row_gemm.take([quantized, nn.Identity(), plain]) == 1
    assert plain.takes_low_rows and not quantized.takes_low_rows
    torch.testing.assert_close(quantized(x), want)
    assert calls == []


def _flashinfer(monkeypatch, cute_dsl=True, gemm=None):
    """A FlashInfer whose CuTe DSL is or isn't installed, on a GPU whose weights the kernels take."""
    monkeypatch.setattr(low_row_gemm, "unavailable", lambda weight: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    for name, module in {
        "flashinfer": {}, "flashinfer.cute_dsl": {},
        "flashinfer.cute_dsl.availability": {"is_cute_dsl_available": lambda: cute_dsl},
        "flashinfer.gemm": {} if gemm is None else {"mm_bf16": gemm},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**module))


def _stand_in(launched, fails_at=None):
    def mm_bf16(a, b, backend, pdl):
        launched.append(tuple(a.shape))
        if a.shape[0] == fails_at:
            raise KeyError("sm_103a")  # what a CuTe DSL older than the GPU raises
        return a @ b
    return mm_bf16


def _keeps_the_plain_gemm(modules):
    for module in modules:
        for rows in (1, 16, low_row_gemm.MAX_ROWS):
            x = torch.randn(rows, HIDDEN)
            assert not module.takes_low_rows and torch.equal(module(x), F.linear(x, module.weight))


@pytest.mark.parametrize("installed", [dict(cute_dsl=False, gemm=_stand_in([])), dict(gemm=None)])
def test_without_the_kernels_every_module_stays_on_its_gemm(monkeypatch, installed):
    _flashinfer(monkeypatch, **installed)
    modules = _modules(bias=False)
    assert low_row_gemm.take(modules) == 0
    _keeps_the_plain_gemm(modules)


@pytest.mark.parametrize("fails_at", [1, 2, 16, low_row_gemm.MAX_ROWS])
def test_a_kernel_that_fails_at_any_row_count_leaves_every_module_on_its_gemm(monkeypatch, caplog, fails_at):
    """The row count picks the kernel: one row multiplies directly where 16 and 32 split K, and only those may fail."""
    launched, votes = [], []
    _flashinfer(monkeypatch, gemm=_stand_in(launched, fails_at))
    modules = _modules(bias=False)
    group = SimpleNamespace(agree=lambda fits: votes.append(fits) or fits)
    with caplog.at_level("INFO"):
        assert low_row_gemm.take(modules, group) == 0
    assert votes == [[0, 0]] and f"didn't start at {fails_at} rows: KeyError" in caplog.text
    assert launched == [(rows, HIDDEN) for rows in range(1, fails_at + 1)], "a shape that failed is tried once"
    _keeps_the_plain_gemm(modules)
    assert launched[-1] == (fails_at, HIDDEN), "a step ran a kernel that failed"


def _a_gpu_that_does_not_answer(monkeypatch, launched):
    """Real eligibility checks on CPU weights that pass for a GPU's, whose capability query raises."""
    asked = []

    def cuda_capability(device):
        asked.append(device)
        raise RuntimeError("the driver query failed")

    unavailable = low_row_gemm.unavailable
    _flashinfer(monkeypatch, gemm=_stand_in(launched))
    monkeypatch.setattr(low_row_gemm, "unavailable", unavailable)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(low_row_gemm, "current_platform",
                        SimpleNamespace(is_cuda=lambda: True, cuda_capability=cuda_capability))
    return asked


def test_a_capability_query_that_raises_is_a_no_in_the_vote(monkeypatch, caplog):
    """It raised before the vote, which the other ranks then waited in."""
    launched, votes = [], []
    modules = _modules(bias=False)
    asked = _a_gpu_that_does_not_answer(monkeypatch, launched)
    with caplog.at_level("INFO"):
        assert low_row_gemm.take(modules, SimpleNamespace(agree=lambda fits: votes.append(fits) or fits)) == 0
    assert votes == [[0, 0]] and len(asked) == len(modules) and launched == []
    assert "didn't answer for its capability: RuntimeError: the driver query failed" in caplog.text
    monkeypatch.undo()
    _keeps_the_plain_gemm(modules)


@pytest.mark.parametrize("launch", ["raises", "returns"])
def test_a_launch_that_breaks_a_gpu_raises_on_every_rank_after_the_vote(monkeypatch, launch):
    """A kernel that breaks the GPU as it runs may leave all 32 launches to return, and the ranks took it. The two
    ranks run one after the other here, the broken one first."""
    launched, synced, votes = [], [], []

    def synchronize(device=None):
        synced.append((device, len(launched)))
        if not votes:
            raise RuntimeError("CUDA error: device lost")

    def agree(fits):
        votes.append(fits)
        return [min(ranks) for ranks in zip(*votes, strict=True)]

    _flashinfer(monkeypatch, gemm=_stand_in(launched, 1 if launch == "raises" else None))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    modules = (*_modules(bias=False), StackedLinear(torch.randn(16, HIDDEN)))  # two shapes on one device
    for broke in (True, False):
        launched.clear()
        synced.clear()
        with pytest.raises(RuntimeError, match="left a GPU of this node unusable") as raised:
            low_row_gemm.take(modules, SimpleNamespace(agree=agree))
        assert (raised.value.__cause__ is not None) is broke
        assert synced == [(torch.device("cpu"), len(launched))], "a device is waited for once, past its last launch"
        assert len(launched) == (2 if launch == "raises" else 2 * low_row_gemm.MAX_ROWS)
        assert not any(module.takes_low_rows for module in modules)
    assert votes == [[-1] * 3, [0 if launch == "raises" else 1] * 3]


def test_each_shape_starts_once_and_the_ranks_agree(monkeypatch):
    launched = []
    _flashinfer(monkeypatch, gemm=_stand_in(launched))
    modules = (*_modules(bias=False), StackedLinear(torch.randn(16, HIDDEN)))
    # another rank can't run the third one's shape
    group = SimpleNamespace(agree=lambda fits: [*fits[:2], 0])
    assert low_row_gemm.take(modules, group) == 2
    assert launched == [(rows, HIDDEN) for rows in range(1, low_row_gemm.MAX_ROWS + 1)] * 2
    assert [module.takes_low_rows for module in modules] == [True, True, False]


def test_no_module_takes_them_on_a_cpu():
    modules = _modules(bias=False)
    assert low_row_gemm.take(modules) == 0
    assert not any(module.takes_low_rows for module in modules)


def test_one_row_cut_from_a_wider_tensor_reaches_the_kernel_compact(monkeypatch):
    """A row of a 5120-wide tensor cut to 4096 keeps its stride of 5120, which the kernels refuse and `contiguous`
    leaves as it is."""
    strides = []

    def mm_bf16(x, weight_t, **kwargs):
        strides.append(x.stride())
        return x @ weight_t

    monkeypatch.setitem(sys.modules, "flashinfer.gemm", SimpleNamespace(mm_bf16=mm_bf16))
    weight = torch.randn(OUT, 4096)
    for rows in (1, 3):
        x = torch.randn(rows, 5120)[:, :4096]
        assert x.shape == (rows, 4096) and x.stride() == (5120, 1) and x.is_contiguous() is (rows == 1)
        assert torch.equal(torch.ops.mstar.low_row_gemm(x, weight), x.contiguous() @ weight.T)
    assert strides == [(4096, 1), (4096, 1)]


# -- two ranks ------------------------------------------------------------------------------------

def _rank(rank: int, fault: str, store: str, out: str) -> None:
    """One of two ranks whose modules `take` the kernels, over a real gloo group. ``fault`` is rank 1's alone. A
    collective the other rank never reaches fails at the group's timeout."""
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    launched, votes, broken = [], [], rank == 1 and fault.startswith("breaks")
    modules = (*_modules(bias=False), StackedLinear(torch.randn(16, HIDDEN)))
    group = CommGroup(rank, rank, [0, 1])
    group.cpu_group = dist.group.WORLD

    def agree(fits, over=group.agree):
        votes.append(fits)
        return over(fits)

    def synchronize(device=None):
        if broken:
            raise RuntimeError("CUDA error: device lost")

    group.agree = agree
    with pytest.MonkeyPatch.context() as patch:
        if rank == 1 and fault == "no capability":
            _a_gpu_that_does_not_answer(patch, launched)
        else:
            _flashinfer(patch, gemm=_stand_in(launched, 1 if broken and fault.endswith("launch") else None))
        patch.setattr(torch.cuda, "synchronize", synchronize)
        try:
            ended = low_row_gemm.take(modules, group)
        except RuntimeError as e:
            ended = f"{e} <- {e.__cause__}"
    torch.save((votes, ended, [module.takes_low_rows for module in modules]), f"{out}/{rank}")
    dist.destroy_process_group()


UNUSABLE = "a launch of FlashInfer's low-row GEMM left a GPU of this node unusable <- "


@pytest.mark.parametrize("fault, vote, ended", [
    ("none", 1, (3, 3)),
    ("no capability", 0, (0, 0)),
    ("breaks at the launch", -1, (f"{UNUSABLE}None", f"{UNUSABLE}CUDA error: device lost")),
    ("breaks as it runs", -1, (f"{UNUSABLE}None", f"{UNUSABLE}CUDA error: device lost")),
], ids=["none", "capability", "launch", "run"])
def test_two_ranks_end_alike_whatever_happens_to_one(tmp_path, fault, vote, ended):
    """Rank 0's GPU runs every kernel. What rank 1's does reaches it through the vote alone: a query that raises keeps
    both on their GEMMs, and a GPU that breaks, at the launch or only once it runs, raises on both."""
    mp.spawn(_rank, args=(fault, str(tmp_path / "store"), str(tmp_path)), nprocs=2)
    ranks = [torch.load(tmp_path / str(rank)) for rank in range(2)]
    assert [votes for votes, *_ in ranks] == [[[1] * 3], [[vote] * 3]]
    assert tuple(each for _, each, _ in ranks) == ended
    assert all(taken == [fault == "none"] * 3 for *_, taken in ranks)


def test_glm_loop_names_the_projections_the_kernels_speed_up():
    from mstar.model.glm_loop.components.causal_lm import GlmLoopForCausalLM
    from mstar.model.glm_loop.config import GlmLoopModelConfig
    from mstar.model.utils import process_weights_after_loading

    model = GlmLoopForCausalLM(GlmLoopModelConfig.reduced(mtp_num_draft_tokens=1))
    process_weights_after_loading(model, torch.device("cpu"))
    named = {id(module): name for name, module in model.named_modules()}
    names = [named[id(m)] for m in model.decode_projections()]
    assert len(set(names)) == 3 * (model.config.num_hidden_layers + 1), "each layer's three, and the MTP layer's"
    assert {name.split("self_attn.")[-1].split("mlp.")[-1] for name in names} == {
        "fused_qkv_a_proj", "q_b_proj", "gate_up_proj", "shared_expert.gate_up_proj"}


@_blackwell
@pytest.mark.parametrize("rows", [1, 4])
def test_the_kernels_take_rows_cut_from_a_wider_tensor(rows):
    torch.manual_seed(0)
    weight = (torch.randn(2048, 4096, device="cuda") * 0.02).to(torch.bfloat16)
    x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)[:, :4096]
    assert x.stride() == (5120, 1)
    want = F.linear(x.float(), weight.float())
    out = torch.ops.mstar.low_row_gemm(x, weight)
    assert float((out.float() - want).norm() / want.norm()) < 0.01


@_blackwell
@pytest.mark.parametrize("rows", [1, 2, 8, 16, 32])
@pytest.mark.parametrize(("n", "k"), [(2624, 6144), (2048, 2048), (6144, 2048), (512, 6144)])
def test_the_kernels_equal_the_fp32_product_eager_and_replayed(rows, n, k):
    torch.manual_seed(0)
    weight = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    assert low_row_gemm.unavailable(weight) is None
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    want = F.linear(x.float(), weight.float())

    def error(out):
        return float((out.float() - want).norm() / want.norm())

    bound = 1.5 * error(F.linear(x, weight))
    assert error(low_row_gemm.linear(x, weight, low_row=True)) < bound
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = low_row_gemm.linear(x, weight, low_row=True)
    graph.replay()
    torch.cuda.synchronize()
    assert error(out) < bound


@_blackwell
def test_without_cute_dsl_a_blackwell_keeps_the_plain_gemm(monkeypatch):
    module = _modules(bias=False)[0].to("cuda", torch.bfloat16)
    x = torch.randn(1, HIDDEN, device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr("flashinfer.cute_dsl.availability.is_cute_dsl_available", lambda: False)
    assert low_row_gemm.take([module]) == 0 and torch.equal(module(x), F.linear(x, module.weight))
    monkeypatch.undo()
    assert low_row_gemm.take([module]) == 1


@_blackwell
@pytest.mark.parametrize("rows, start, weight_start", [(0, 0, 0), (1, 1, 0), (32, 1, 0), (2, 0, 1), (33, 0, 0)])
def test_operands_the_kernels_refuse_get_the_plain_product_eager_and_replayed(rows, start, weight_start):
    n, k = 256, 2048
    torch.manual_seed(0)
    x = torch.randn(rows * k + 1, device="cuda", dtype=torch.bfloat16)[start:start + rows * k].view(rows, k)
    weight = torch.randn(n * k + 1, device="cuda", dtype=torch.bfloat16)
    weight = weight[weight_start:weight_start + n * k].view(n, k)
    assert (low_row_gemm.unavailable(weight) is None) == (weight_start == 0)
    want = F.linear(x, weight)
    assert torch.equal(low_row_gemm.linear(x, weight, low_row=True), want)
    if rows:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = low_row_gemm.linear(x, weight, low_row=True)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, want)


# each kernel FlashInfer picks from by the row count, and what compiles it, once a tile
_BUILDERS = {
    "dense_bf16_gemm_direct": "_get_compiled_direct_kernel", "dense_bf16_gemm_warp_splitk": "_compile",
    "dense_bf16_gemm_sm100_splitk": "_get_compiled_splitk_kernel",
}


@_blackwell
@pytest.mark.parametrize(("n", "k"), [(2624, 6144), (2048, 2048), (6144, 2048), (512, 6144)])
def test_no_step_builds_a_kernel_that_taking_the_module_did_not(n, k):
    """GLM-5.4's projections at a TP8 rank. A kernel a step was first to build could fail there, with nothing to fall
    back on."""
    builders = [getattr(importlib.import_module(f"flashinfer.gemm.kernels.{name}"), builder)
                for name, builder in _BUILDERS.items()]
    module = ColumnParallelLinear(CommGroup.trivial(), k, n, gather_output=False, bias=False).to("cuda", torch.bfloat16)
    torch.nn.init.normal_(module.weight, std=0.02)
    for builder in builders:
        builder.cache_clear()
    assert low_row_gemm.take([module]) == 1
    built = [builder.cache_info().misses for builder in builders]
    assert sum(built) > 1
    for rows in range(1, low_row_gemm.MAX_ROWS + 1):
        module(torch.randn(rows, k, device="cuda", dtype=torch.bfloat16))
    assert [builder.cache_info().misses for builder in builders] == built


@_blackwell
def test_split_k_kernels_that_do_not_run_leave_a_real_module_on_its_gemm(monkeypatch):
    """A 256 x 2048 weight: direct to 8 rows, split K from 9."""
    def missing(*args, **kwargs):
        raise RuntimeError("no split-K kernel")

    for name in ("dense_bf16_gemm_sm100_splitk", "dense_bf16_gemm_warp_splitk"):
        monkeypatch.setattr(f"flashinfer.gemm.kernels.{name}.{_BUILDERS[name]}", missing)
    module = ColumnParallelLinear(CommGroup.trivial(), 2048, 256, gather_output=False, bias=False)
    module.to("cuda", torch.bfloat16)
    torch.nn.init.normal_(module.weight, std=0.02)
    assert low_row_gemm.take([module]) == 0
    x = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(module(x), F.linear(x, module.weight))
