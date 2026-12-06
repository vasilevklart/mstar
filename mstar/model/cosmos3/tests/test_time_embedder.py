"""The timestep embedder stays fp32: the transformer's precision policy keeps it so.

The DiT and reasoner submodules share one transformer. Before node policies, the worker cast each submodule to
bf16 in load order, and a reasoner cast that ran after the DiT's re-cast the shared embedder to bf16; the fp32
timestep features then failed the matmul (batched CFG requests returned 500 and the image-gen capture failed, on
about half of the launches). Both nodes now declare one policy, which the engine applies and checks per node.
"""

import torch

from mstar.engine.precision import apply_loaded_precision, apply_precision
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


def test_a_reasoner_loaded_first_builds_the_shared_transformer_at_its_own_path():
    # the reasoner's policy names the embedder under model.transformer; built at the dit's path, its glob
    # matched nothing and the embedder came out bf16, for the reasoner and for the dit that reuses it, and the
    # engine's check after the load refused the reasoner
    model = Cosmos3Model(model_path_hf="unused", skip_weight_loading=True)
    model.config = _tiny_edge_config()
    reasoner = model.get_submodule(REASONER_NODE)
    transformer = reasoner.model.transformer
    assert _embedder_dtypes(transformer) == {torch.float32}
    apply_loaded_precision(reasoner, model.get_node_precision(REASONER_NODE))
    assert model.get_submodule(DIT_NODE).transformer is transformer
    assert {p.dtype for name, p in transformer.named_parameters() if not name.startswith("time_embedder.")} == {
        torch.bfloat16
    }


def test_the_reasoner_pins_the_embedder_where_it_holds_the_transformer():
    config = _tiny_edge_config()
    with torch.device("meta"):
        transformer = Cosmos3OmniTransformer(config)
    reasoner = Cosmos3ReasonerSubmodule(transformer=transformer, config=config)
    apply_precision(reasoner, object.__new__(Cosmos3Model).get_node_precision(REASONER_NODE))
    assert _embedder_dtypes(transformer) == {torch.float32}, "the reasoner's glob names the embedder by its path"
