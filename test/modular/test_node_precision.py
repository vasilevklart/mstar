"""A node's precision policy: allocation and the load-time cast with fp32
islands, the YAML tighten/refuse rules, and the engine reading one policy for
load, resources and the autocast scope (CPU, mock submodules)."""
import gc
import types
import weakref

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.distributed.communication import WorkerParallelGroups
from mstar.engine.precision import (
    NodePrecision,
    apply_loaded_precision,
    apply_precision,
    load_node,
    materialize,
)
from mstar.engine.resources import KVSpec
from mstar.engine.resources.kv.config import PagedKVConfig
from mstar.engine.resources.kv.transfer import TransferEngineInfo
from mstar.model.submodule_base import NodeSubmodule
from mstar.testing_utils.model import StubModel
from mstar.worker.engine_manager import EngineManager


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.norm = torch.nn.LayerNorm(4)
        self.register_buffer("scale", torch.ones(4))
        self.register_buffer("index", torch.arange(4))


class _Node(NodeSubmodule):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(), _Block()])
        self.head = torch.nn.Linear(4, 2)

    def prepare_inputs(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError


# --- the policy itself ------------------------------------------------------------


def test_fp32_modules_and_their_children_stay_fp32():
    node = apply_precision(_Node(), NodePrecision(torch.bfloat16, fp32_modules=("blocks.*.norm", "head")))
    for block in node.blocks:
        assert block.proj.weight.dtype is torch.bfloat16
        assert block.scale.dtype is torch.bfloat16
        assert block.norm.weight.dtype is torch.float32
        # integer buffers are never cast
        assert block.index.dtype is torch.int64
    assert node.head.weight.dtype is torch.float32


def test_params_and_buffers_match_by_name_and_keep_their_identity():
    node = _Node()
    weight = node.blocks[0].proj.weight
    weight.weight_loader = "kept"
    apply_precision(node, NodePrecision(torch.bfloat16, fp32_modules=("blocks.0.proj.bias", "*.scale")))
    assert node.blocks[0].proj.weight is weight and weight.weight_loader == "kept"
    assert weight.dtype is torch.bfloat16
    assert node.blocks[0].proj.bias.dtype is torch.float32
    assert node.blocks[1].proj.bias.dtype is torch.bfloat16
    assert all(block.scale.dtype is torch.float32 for block in node.blocks)


def test_none_keeps_the_build_dtype_but_still_pins_islands():
    node = _Node().to(torch.float16)
    apply_precision(node, NodePrecision(None, fp32_modules=("head",), autocast=False))
    assert node.blocks[0].proj.weight.dtype is torch.float16
    assert node.head.weight.dtype is torch.float32


def test_materialize_allocates_in_the_final_dtype():
    with torch.device("meta"):
        node = _Node()
    node = materialize(node, NodePrecision(torch.bfloat16, fp32_modules=("head",)), "cpu")
    assert node.blocks[0].proj.weight.dtype is torch.bfloat16
    assert node.head.weight.dtype is torch.float32


def test_a_part_of_a_node_matches_the_globs_at_its_path():
    with torch.device("meta"):
        block = _Block()
    block = materialize(block, NodePrecision(torch.bfloat16, fp32_modules=("blocks.1.norm", "head")), "cpu", "blocks.1")
    assert block.norm.weight.dtype is torch.float32, "the glob names the block by its path in the node"
    assert block.proj.weight.dtype is torch.bfloat16


def test_a_glob_naming_the_part_itself_pins_all_of_it():
    with torch.device("meta"):
        block = _Block()
    block = materialize(block, NodePrecision(torch.bfloat16, fp32_modules=("blocks.1",)), "cpu", "blocks.1")
    assert {p.dtype for p in block.parameters()} == {torch.float32}, "the part's own path is a name the globs match"


def test_a_glob_naming_a_module_that_holds_the_part_pins_all_of_it():
    # as on the whole node, where the glob matches the holder and everything under it stays fp32;
    # loaded bf16, the whole node's apply_loaded_precision would refuse to widen the part
    with torch.device("meta"):
        block = _Block()
    block = materialize(block, NodePrecision(torch.bfloat16, fp32_modules=("blocks",)), "cpu", "blocks.1")
    assert {p.dtype for p in block.parameters()} == {torch.float32}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for peak memory")
def test_materialize_never_allocates_bf16_params_in_fp32():
    device = torch.device("cuda")
    with torch.device("meta"):
        node = torch.nn.Linear(4096, 4096, bias=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    materialize(node, NodePrecision(torch.bfloat16), device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert peak == 4096 * 4096 * 2


def test_a_tensor_loaded_narrower_than_its_policy_is_refused():
    node = _Node().to(torch.bfloat16)
    with pytest.raises(ValueError, match=r"head\.weight \(torch\.bfloat16, policy torch\.float32\)"):
        apply_loaded_precision(node, NodePrecision(torch.bfloat16, fp32_modules=("head",)))


# --- YAML -------------------------------------------------------------------------


class _Model(StubModel):
    """A model that declares each node's policy up front; an undeclared node
    gets ``Model``'s default."""

    def __init__(self, precisions, resources=()):
        self._precisions = precisions
        self._resources = list(resources)
        self.built_with = {}

    def get_node_precision(self, node_name):
        return self._precisions.get(node_name, NodePrecision(torch.bfloat16))

    def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
        self.built_with[node_name] = precision
        return _Node()

    def get_node_resources(self):
        return self._resources


def _build(model, nodes, model_config=None) -> EngineManager:
    return EngineManager.build(
        node_names=set(nodes),
        device=torch.device("cpu"),
        model_config={
            "node_groups": [{"node_names": sorted(nodes), "ranks": [0]}],
            **(model_config or {}),
        },
        parallel_groups=WorkerParallelGroups(num_workers=1, global_rank=0),
        transfer_engine_info=TransferEngineInfo(
            my_entity_id="test", my_session_id="test",
            transfer_engine=LocalTransferEngine("test"),
        ),
        model=model,
        graph_runtime=types.SimpleNamespace(),
    )


def test_engine_reads_one_policy_for_load_resources_and_scope():
    kv = PagedKVConfig(num_layers=1, num_kv_heads=1, head_dim=8, max_seq_len=16, max_num_pages=2, page_size=8)
    model = _Model(
        {
            "llm": NodePrecision(torch.bfloat16, fp32_modules=("head",)),
            "encoder": NodePrecision(torch.float16, autocast=True),
            "codec": NodePrecision(None),
        },
        resources=[KVSpec(resource_key="kv", nodes={"llm"}, config=kv)],
    )
    manager = _build(model, {"llm", "encoder", "codec", "undeclared"})
    try:
        engine = manager.engine
        assert model.built_with == {name: engine._submodules[name].precision for name in model.built_with}
        llm = engine._submodules["llm"]
        assert engine._autocast_dtype_for("llm") is None
        assert llm.submodule.blocks[0].proj.weight.dtype is torch.bfloat16
        assert llm.submodule.head.weight.dtype is torch.float32
        # the resource inherits the param dtype even with autocast off
        assert engine._resources["kv"].kv_cache.tensor.dtype is torch.bfloat16
        assert engine._autocast_dtype_for("encoder") is torch.float16
        assert engine._submodules["encoder"].submodule.head.weight.dtype is torch.float16
        # None keeps the build dtype (float32 here) and runs without autocast
        assert engine._autocast_dtype_for("codec") is None
        assert engine._submodules["codec"].submodule.head.weight.dtype is torch.float32
        assert engine._autocast_dtype_for("undeclared") is None
    finally:
        manager.shutdown()


def test_yaml_node_block_reaches_the_build_and_the_policy():
    model = _Model({"llm": NodePrecision(torch.bfloat16)})
    config = {"nodes": {"llm": {"precision": {"param_dtype": "float32", "autocast": False}}}}
    manager = _build(model, {"llm"}, config)
    try:
        assert model.built_with["llm"] == NodePrecision(torch.float32, autocast=False)
        assert manager.engine._submodules["llm"].precision == NodePrecision(torch.float32, autocast=False)
    finally:
        manager.shutdown()


_UNROUNDED = 1 + 2**-10  # bf16 rounds it to 1


class _Loading(_Model):
    """Builds on meta and loads ``head`` with a value bf16 cannot hold."""

    def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
        with torch.device("meta"):
            node = _Node()
        node = materialize(node, precision, device)
        node.head.weight.data.fill_(_UNROUNDED)
        return node


def test_a_yaml_fp32_island_loads_unrounded():
    model = _Loading({"llm": NodePrecision(torch.bfloat16)})
    manager = _build(model, {"llm"}, {"nodes": {"llm": {"precision": {"fp32_modules": ["head"]}}}})
    try:
        head = manager.engine._submodules["llm"].submodule.head.weight
        assert head.dtype is torch.float32
        assert torch.all(head == _UNROUNDED), "the island was loaded in bf16 and widened after"
    finally:
        manager.shutdown()


def test_nodes_sharing_a_module_must_agree():
    shared = torch.nn.Linear(4, 4)

    class _Sharing(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            node = _Node()
            node.shared = shared
            return node

    agreeing = _Sharing({n: NodePrecision(torch.bfloat16, autocast=False) for n in ("a", "b")})
    _build(agreeing, {"a", "b"}).shutdown()
    clashing = _Sharing({
        "a": NodePrecision(torch.bfloat16, autocast=False),
        "b": NodePrecision(torch.bfloat16, fp32_modules=("shared",), autocast=False),
    })
    with pytest.raises(ValueError, match=r"shared\.weight of node 'a' and shared\.weight of node 'b' are one tensor"):
        _build(clashing, {"a", "b"})


def test_a_param_two_nodes_hold_under_different_modules_must_agree():
    # each node holds its own Linear, and the two share one weight
    weight = torch.nn.Parameter(torch.ones(4, 4))

    class _Tying(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            node = _Node()
            node.tied = torch.nn.Linear(4, 4)
            node.tied.weight = weight
            return node

    clashing = _Tying({
        "a": NodePrecision(torch.bfloat16, fp32_modules=("tied",), autocast=False),
        "b": NodePrecision(torch.bfloat16, autocast=False),
    })
    with pytest.raises(ValueError, match=r"tied\.weight of node 'a' and tied\.weight of node 'b' are one tensor"):
        _build(clashing, {"a", "b"})


def test_a_node_loaded_outside_the_engine_gets_its_policy_and_the_engines_checks():
    # a reference pipeline or a test loads one node at a time; a model's loads are checked against each other
    # as the engine's are
    shared = torch.nn.Linear(4, 4)

    class _Sharing(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            self.built_with[node_name] = precision
            node = _Node()
            node.shared = shared
            return node

    model = _Sharing({"a": NodePrecision(torch.bfloat16, fp32_modules=("head",))})
    a = load_node(model, "a", "cpu")
    assert model.built_with["a"] == model.get_node_precision("a")
    assert a.head.weight.dtype is torch.float32 and a.blocks[0].proj.weight.dtype is torch.bfloat16
    with pytest.raises(ValueError, match=r"shared\.weight of node 'a' and shared\.weight of node 'b' are one tensor"):
        load_node(model, "b", "cpu", NodePrecision(torch.float32))


def test_a_refused_load_records_nothing():
    shared = torch.nn.Linear(4, 4).to(torch.bfloat16)

    class _Sharing(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            node = _Node()
            node.shared = shared
            return node

    model = _Sharing({})
    # passes the shared-tensor check, then apply_loaded_precision refuses to widen what loaded bf16
    with pytest.raises(ValueError, match="widening"):
        load_node(model, "a", "cpu", NodePrecision(torch.bfloat16, fp32_modules=("shared",)))
    # the refused load recorded nothing, so its retry under another policy is no conflict with it
    load_node(model, "a", "cpu", NodePrecision(torch.bfloat16))
    assert shared.weight.dtype is torch.bfloat16
    with pytest.raises(ValueError, match=r"shared\.weight of node 'a' and shared\.weight of node 'b' are one tensor"):
        load_node(model, "b", "cpu", NodePrecision(torch.float32))
    assert shared.weight.dtype is torch.bfloat16


def test_a_record_keeps_no_node_alive_and_a_freed_objects_entry_names_nothing():
    # it holds weak references: a node the caller drops is freed, and an entry whose object is gone names
    # nothing, though a new object may take its id
    built = {}

    class _Buffered(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            node = built.pop(node_name, None) or _Node()
            node.register_buffer("scale", torch.ones(4))  # keyed by the node itself
            return node

    model = _Buffered({})
    dropped = weakref.ref(load_node(model, "a", "cpu", NodePrecision(torch.bfloat16)))
    gc.collect()
    assert dropped() is None

    gone = weakref.ref(_Node())
    gc.collect()
    assert gone() is None
    built["b"] = b = _Node()
    # an entry whose object is gone, under the key node "b" takes, as where "b" was given that object's id
    model.loaded_dtypes[(id(b), "scale")] = ("a", "scale", torch.bfloat16, gone)
    assert load_node(model, "b", "cpu", NodePrecision(torch.float32)).scale.dtype is torch.float32


def test_a_refused_load_drops_the_node_it_built_and_keeps_one_cached_before_it():
    # a model that builds each node once would hand a retry the node built for the refused load
    class _Caching(_Model):
        def get_submodule(self, node_name, device="cpu", tp_group=None, precision=NodePrecision(None)):
            if node_name not in self._submodule_cache:
                self.built_with[node_name] = precision
                self._submodule_cache[node_name] = _Node().to(torch.bfloat16)  # without the policy's islands
            return self._submodule_cache[node_name]

    model = _Caching({})
    pinned = NodePrecision(torch.bfloat16, fp32_modules=("head",))
    with pytest.raises(ValueError, match="widening"):
        load_node(model, "a", "cpu", pinned)
    assert "a" not in model._submodule_cache
    a = load_node(model, "a", "cpu", NodePrecision(torch.bfloat16))
    assert model.built_with["a"] == NodePrecision(torch.bfloat16), "the retry got the refused load's node"
    # an earlier load's caller holds the cached node, so a refused load of it keeps it
    with pytest.raises(ValueError, match=r"head\.weight of node 'a' and head\.weight of node 'a' are one tensor"):
        load_node(model, "a", "cpu", pinned)
    assert model._submodule_cache["a"] is a


def test_quantized_tensors_survive_the_cast():
    # a tensor a quant pass (or a pre-quantized checkpoint) left in fp8 keeps its dtype
    node = _Node()
    node.blocks[0].proj.weight.data = node.blocks[0].proj.weight.data.to(torch.float8_e4m3fn)
    apply_precision(node, NodePrecision(torch.bfloat16))
    assert node.blocks[0].proj.weight.dtype is torch.float8_e4m3fn
    assert node.blocks[1].proj.weight.dtype is torch.bfloat16
