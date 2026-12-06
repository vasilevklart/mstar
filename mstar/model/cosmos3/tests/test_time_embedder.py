"""The timestep embedder stays fp32: the transformer's precision policy keeps it so.

The DiT and reasoner submodules share one transformer. Before node policies, the worker cast each submodule to
bf16 in load order, and a reasoner cast that ran after the DiT's re-cast the shared embedder to bf16; the fp32
timestep features then failed the matmul (batched CFG requests returned 500 and the image-gen capture failed, on
about half of the launches). Both nodes now declare one policy, which the engine applies and checks per node.
"""

import pytest
import torch

from mstar.engine.precision import NodePrecision, apply_loaded_precision, apply_precision, apply_yaml_precision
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
    transformer = model.get_submodule(DIT_NODE).transformer
    assert _embedder_dtypes(transformer) == {torch.float32}
    assert {p.dtype for name, p in transformer.named_parameters() if not name.startswith("time_embedder.")} == {
        torch.bfloat16
    }


def _tiny_model():
    model = Cosmos3Model(model_path_hf="unused", skip_weight_loading=True)
    model.config = _tiny_edge_config()
    return model


@pytest.mark.parametrize(
    "order", [(DIT_NODE, REASONER_NODE), (REASONER_NODE, DIT_NODE)], ids=["dit-first", "reasoner-first"],
)
def test_both_nodes_share_one_transformer_whichever_loads_first(monkeypatch, order):
    # the reasoner's policy names the embedder under model.transformer; built at the dit's path, its glob
    # matched nothing and the embedder came out bf16, for the reasoner and for the dit that reuses it, and the
    # engine's check after the load refused the reasoner
    builds = []
    build = Cosmos3Model._build_transformer_uncached

    def counted(self, *args, **kwargs):  # each build loads the checkpoint
        builds.append(args)
        return build(self, *args, **kwargs)

    monkeypatch.setattr(Cosmos3Model, "_build_transformer_uncached", counted)
    model = _tiny_model()
    nodes = {}
    for name in order:  # as the engine loads them: each node's load, then its policy's check and cast
        nodes[name] = model.get_submodule(name)
        apply_loaded_precision(nodes[name], model.get_node_precision(name))
    transformer = nodes[DIT_NODE].transformer
    assert nodes[REASONER_NODE].model.transformer is transformer
    assert len(builds) == 1, "the checkpoint loaded twice"
    assert _embedder_dtypes(transformer) == {torch.float32}
    assert {p.dtype for name, p in transformer.named_parameters() if not name.startswith("time_embedder.")} == {
        torch.bfloat16
    }


def test_a_reasoner_whose_policy_pins_a_module_holding_the_transformer_loads_it_fp32():
    # a reasoner-only worker with nodes.reasoner.precision.fp32_modules: [model]; the glob names a module above
    # the transformer, which was built alone, so its weights came out bf16 and the check after the load refused
    # to widen them
    model = _tiny_model()
    precision = apply_yaml_precision(
        model.get_node_precision(REASONER_NODE), REASONER_NODE, {"fp32_modules": ["model"]},
    )
    reasoner = model.get_submodule(REASONER_NODE, precision=precision)
    assert {p.dtype for p in reasoner.model.transformer.parameters()} == {torch.float32}
    apply_loaded_precision(reasoner, precision)


def test_a_load_that_asks_the_shared_transformer_for_other_dtypes_is_refused():
    model = _tiny_model()
    model.get_submodule(DIT_NODE)
    with pytest.raises(ValueError, match="shares the transformer an earlier load built"):
        model.get_submodule(REASONER_NODE, precision=NodePrecision(torch.float32))
    with pytest.raises(ValueError, match="shares the transformer an earlier load built"):
        model.get_submodule(DIT_NODE, precision=NodePrecision(torch.float32))  # its own cached node too
    model.get_submodule(REASONER_NODE)  # its own policy agrees


def test_the_reasoner_pins_the_embedder_where_it_holds_the_transformer():
    config = _tiny_edge_config()
    with torch.device("meta"):
        transformer = Cosmos3OmniTransformer(config)
    reasoner = Cosmos3ReasonerSubmodule(transformer=transformer, config=config)
    apply_precision(reasoner, object.__new__(Cosmos3Model).get_node_precision(REASONER_NODE))
    assert _embedder_dtypes(transformer) == {torch.float32}, "the reasoner's glob names the embedder by its path"
