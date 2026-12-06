"""The timestep embedder stays fp32: the transformer's precision policy keeps it so.

The DiT and reasoner submodules share one transformer. Before node policies, the worker cast each submodule to
bf16 in load order, and a reasoner cast that ran after the DiT's re-cast the shared embedder to bf16; the fp32
timestep features then failed the matmul (batched CFG requests returned 500 and the image-gen capture failed, on
about half of the launches). Both nodes now declare one policy, which the engine applies and checks per node.
"""

import pytest
import torch

from mstar.engine.precision import NodePrecision, apply_precision, apply_yaml_precision, load_node
from mstar.model.cosmos3.components.transformer import Cosmos3OmniTransformer, TimestepEmbedder
from mstar.model.cosmos3.cosmos3_model import DIT_NODE, REASONER_NODE, TRANSFORMER_PRECISION, Cosmos3Model
from mstar.model.cosmos3.submodules import Cosmos3ReasonerSubmodule
from mstar.model.cosmos3.tests.test_edge import _init_all, _tiny_edge_config


def _embedder_dtypes(module):
    emb = getattr(module, "time_embedder", module)
    return {p.dtype for p in emb.parameters()}


def test_policy_keeps_the_embedder_fp32_and_casts_the_rest():
    with torch.device("meta"):
        model = Cosmos3OmniTransformer(_tiny_edge_config())
    apply_precision(model, TRANSFORMER_PRECISION)
    assert _embedder_dtypes(model) == {torch.float32}
    assert model.proj_in.weight.dtype == torch.bfloat16
    model = model.to_empty(device="cpu")
    _init_all(model)
    assert _embedder_dtypes(model) == {torch.float32}
    assert {p.dtype for name, p in model.named_parameters() if not name.startswith("time_embedder.")} == {
        torch.bfloat16
    }


def test_embedder_forward_takes_fp32_and_bf16_timestep_features():
    emb = TimestepEmbedder(in_channels=8, time_embed_dim=16)
    assert _embedder_dtypes(emb) == {torch.float32}
    feats = torch.randn(3, 8)
    out32 = emb(feats)
    out16 = emb(feats.to(torch.bfloat16))
    assert out32.dtype == torch.float32 and out16.dtype == torch.float32
    assert torch.allclose(out32, emb(feats.float()))
    torch.testing.assert_close(out16, emb(feats.to(torch.bfloat16).float()))


def test_a_dit_loaded_outside_the_engine_takes_its_nodes_policy():
    # the reference pipeline and the GPU tests load the dit with no precision, which left the meta
    # device's fp32 on the transformer: bf16 inputs then failed its linears, and its denoise drifted
    model = Cosmos3Model(model_path_hf="unused", skip_weight_loading=True)
    model.config = _tiny_edge_config()
    transformer = load_node(model, DIT_NODE, "cpu").transformer
    assert _embedder_dtypes(transformer) == {torch.float32}
    assert {p.dtype for name, p in transformer.named_parameters() if not name.startswith("time_embedder.")} == {
        torch.bfloat16
    }


def _tiny_model():
    model = Cosmos3Model(model_path_hf="unused", skip_weight_loading=True)
    model.config = _tiny_edge_config()
    return model


def _tiny_checkpoint(path) -> dict[str, torch.Tensor]:
    """A ``transformer/`` shard of the tiny config's weights, named as the checkpoint names them (q, k
    and v apart), in fp32; returns them by the loaded model's names."""
    from safetensors.torch import save_file

    transformer = Cosmos3OmniTransformer(_tiny_edge_config())
    _init_all(transformer)
    splits = {name: m._qkv_split for name, m in transformer.named_modules() if hasattr(m, "_qkv_split")}
    params = {name: p.detach().clone() for name, p in transformer.named_parameters()}
    shard = {}
    for name, tensor in params.items():
        owner, _, leaf = name.rpartition(".to_qkv.")
        if leaf and owner in splits:
            for part, rows in zip(("to_q", "to_k", "to_v"), tensor.split(splits[owner]), strict=True):
                shard[f"{owner}.{part}.{leaf}"] = rows.contiguous()
        else:
            shard[name] = tensor
    (path / "transformer").mkdir()
    save_file(shard, path / "transformer" / "diffusion_pytorch_model.safetensors")
    return params


def _loading_model(monkeypatch, tmp_path):
    """A tiny model that loads its transformer from a checkpoint in ``tmp_path``, the checkpoint's weights,
    and the list each transformer load appends to."""
    from mstar.model.cosmos3 import loader

    saved = _tiny_checkpoint(tmp_path)
    loads = []
    load = loader.load_transformer_weights
    monkeypatch.setattr(loader, "load_transformer_weights", lambda *a, **kw: loads.append(a) or load(*a, **kw))
    monkeypatch.setattr(Cosmos3Model, "_build_scheduler", lambda self: None)  # the dit's, which this doesn't read
    model = _tiny_model()
    model.skip_weight_loading, model._repo_dir = False, tmp_path  # built without them, then loading for real
    return model, saved, loads


@pytest.mark.parametrize(
    "order", [(DIT_NODE, REASONER_NODE), (REASONER_NODE, DIT_NODE)], ids=["dit-first", "reasoner-first"],
)
def test_both_nodes_share_one_transformer_whichever_loads_first(monkeypatch, tmp_path, order):
    # the reasoner's policy names the embedder under model.transformer; built at the dit's path, its glob
    # matched nothing and the embedder came out bf16, for the reasoner and for the dit that reuses it, and the
    # engine's check after the load refused the reasoner
    model, saved, loads = _loading_model(monkeypatch, tmp_path)
    nodes = {}
    for name in order:  # as the engine loads them
        nodes[name] = load_node(model, name, "cpu")
    transformer = nodes[DIT_NODE].transformer
    assert nodes[REASONER_NODE].model.transformer is transformer
    assert len(loads) == 1, f"the checkpoint loaded {len(loads)} times"
    loaded = dict(transformer.named_parameters())
    for name, p in loaded.items():
        if name.startswith("time_embedder."):  # loaded into fp32, so unrounded
            assert p.dtype == torch.float32 and torch.equal(p, saved[name]), name
        else:  # the fused q / k / v too, stacked back from the checkpoint's three
            assert p.dtype == torch.bfloat16 and torch.equal(p, saved[name].to(torch.bfloat16)), name


def test_a_reasoner_whose_policy_pins_a_module_holding_the_transformer_loads_it_fp32():
    # a reasoner-only worker with nodes.reasoner.precision.fp32_modules: [model]; the glob names a module above
    # the transformer, which was built alone, so its weights came out bf16 and the check after the load refused
    # to widen them
    model = _tiny_model()
    precision = apply_yaml_precision(
        model.get_node_precision(REASONER_NODE), REASONER_NODE, {"fp32_modules": ["model"]},
    )
    reasoner = load_node(model, REASONER_NODE, "cpu", precision)
    assert {p.dtype for p in reasoner.model.transformer.parameters()} == {torch.float32}


def test_a_load_that_gives_the_shared_transformer_other_dtypes_is_refused():
    # the engine's check, reached for Cosmos3: each node's load is refused where its policy and an earlier load's
    # disagree on the transformer they share, before its cast would change the other node's numerics
    model = _tiny_model()
    dit = load_node(model, DIT_NODE, "cpu")
    with pytest.raises(ValueError, match=r"are one tensor, which their precision policies give torch\.bfloat16 and "):
        load_node(model, REASONER_NODE, "cpu", NodePrecision(torch.float32))
    with pytest.raises(ValueError, match="are one tensor"):
        load_node(model, DIT_NODE, "cpu", NodePrecision(torch.float32))  # its own cached node too
    # its own policy agrees, and the refused load of the dit kept it, with the transformer, for the reasoner
    assert load_node(model, REASONER_NODE, "cpu").model.transformer is dit.transformer


def test_a_refused_load_leaves_no_transformer_for_its_retry(monkeypatch, tmp_path):
    # the transformer is built at its path in the node, where a glob that names another part is no error, so the
    # check after the load refuses a misspelled glob; the transformer that load built leaves the model with its
    # node, and the load with the glob fixed builds one in its own policy
    def pinning(node, *globs):
        return apply_yaml_precision(model.get_node_precision(node), node, {"fp32_modules": list(globs)})

    model, _, loads = _loading_model(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="'transformer.proj_in.weigth' matches no"):
        load_node(model, DIT_NODE, "cpu", pinning(DIT_NODE, "transformer.proj_in.weigth"))
    fixed = load_node(model, DIT_NODE, "cpu", pinning(DIT_NODE, "transformer.proj_in.weight"))
    assert fixed.transformer.proj_in.weight.dtype == torch.float32 and len(loads) == 2
    # a refused load of a node that shares it, or of the cached node, keeps the transformer the dit holds
    with pytest.raises(ValueError, match="'model.transformer.proj_in.weigth' matches no"):
        load_node(model, REASONER_NODE, "cpu", pinning(
            REASONER_NODE, "model.transformer.proj_in.weight", "model.transformer.proj_in.weigth",
        ))
    with pytest.raises(ValueError, match="'transformer.proj_in.weigth' matches no"):
        load_node(model, DIT_NODE, "cpu", pinning(DIT_NODE, "transformer.proj_in.weight", "transformer.proj_in.weigth"))
    reasoner = load_node(model, REASONER_NODE, "cpu", pinning(REASONER_NODE, "model.transformer.proj_in.weight"))
    assert reasoner.model.transformer is fixed.transformer and len(loads) == 2


def test_the_reasoner_pins_the_embedder_where_it_holds_the_transformer():
    config = _tiny_edge_config()
    with torch.device("meta"):
        transformer = Cosmos3OmniTransformer(config)
    reasoner = Cosmos3ReasonerSubmodule(transformer=transformer, config=config)
    apply_precision(reasoner, object.__new__(Cosmos3Model).get_node_precision(REASONER_NODE))
    assert _embedder_dtypes(transformer) == {torch.float32}, "the reasoner's glob names the embedder by its path"
