"""A first start downloads what a model's loader reads, not every file of its
Hugging Face repo: these repos also ship other formats of the same weights,
other variants' weights and sample assets (24.7 GB for whisper-large-v3's
3.1 GB). Each case runs the model's own download call against a hub that
returns what the call's patterns select, as ``snapshot_download`` filters a
repo, from the repo's file list (its tree on 2026-12-01)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")

WEIGHTS = (".safetensors", ".pt", ".pth", ".bin", ".msgpack", ".onnx")

WHISPER_V3 = [
    ".gitattributes", "README.md", "added_tokens.json", "config.json", "flax_model.msgpack", "generation_config.json",
    "merges.txt", "model.fp32-00001-of-00002.safetensors", "model.fp32-00002-of-00002.safetensors",
    "model.safetensors", "model.safetensors.index.fp32.json", "normalizer.json", "preprocessor_config.json",
    "pytorch_model.bin", "pytorch_model.bin.index.fp32.json", "pytorch_model.fp32-00001-of-00002.bin",
    "pytorch_model.fp32-00002-of-00002.bin", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json",
]
WHISPER_READS = [
    "config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json", "normalizer.json", "model.safetensors",
]


def _index(*shards: str) -> str:
    return json.dumps({"weight_map": {f"w{i}": shard for i, shard in enumerate(shards)}})


# fine-tunes: one saved in Hugging Face's standard shards, one under names of its own
SHARDED = {
    "config.json": "", "model.safetensors.index.json": _index("model-00001-of-00002.safetensors",
                                                              "model-00002-of-00002.safetensors"),
    "model-00001-of-00002.safetensors": "", "model-00002-of-00002.safetensors": "", "pytorch_model.bin": "",
}
RENAMED = {"config.json": "", "model.safetensors.index.json": _index("shards/encoder.safetensors",
                                                                     "shards/decoder.safetensors"),
           "shards/encoder.safetensors": "", "shards/decoder.safetensors": "", "pytorch_model.bin": ""}


def _klein(size: str, transformer_shards: int, text_encoder_shards: int) -> tuple[dict[str, str], list[str]]:
    encoder = [f"model-0000{i}-of-0000{text_encoder_shards}.safetensors" for i in range(1, text_encoder_shards + 1)]
    files = {"text_encoder/model.safetensors.index.json": _index(*encoder)}
    files.update(dict.fromkeys((f"text_encoder/{shard}" for shard in encoder), ""))
    if transformer_shards == 1:
        files["transformer/diffusion_pytorch_model.safetensors"] = ""
    else:
        dit = [f"diffusion_pytorch_model-0000{i}-of-0000{transformer_shards}.safetensors"
               for i in range(1, transformer_shards + 1)]
        files["transformer/diffusion_pytorch_model.safetensors.index.json"] = _index(*dit)
        files.update(dict.fromkeys((f"transformer/{shard}" for shard in dit), ""))
    files.update(dict.fromkeys([
        "model_index.json", "scheduler/scheduler_config.json", "transformer/config.json", "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors", "text_encoder/config.json", "text_encoder/generation_config.json",
        "tokenizer/added_tokens.json", "tokenizer/chat_template.jinja", "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
        "tokenizer/vocab.json",
    ], ""))
    reads = list(files)
    files.update(dict.fromkeys([".gitattributes", "LICENSE.md", "README.md", "editing.jpg", "others.jpg",
                                "realism.jpg", f"flux-2-klein-{size}.safetensors"], ""))
    return files, reads


KLEIN_4B = _klein("4b", 1, 2)
KLEIN_9B = _klein("9b", 2, 4)
CHATTERBOX = [
    ".gitattributes", "Cangjie5_TC.json", "README.md", "conds.pt", "grapheme_mtl_merged_expanded_v1.json",
    "mtl_tokenizer.json", "s3gen.pt", "s3gen.safetensors", "s3gen_v3.pt", "s3gen_v3.safetensors",
    "t3_23lang.safetensors", "t3_cfg.pt", "t3_cfg.safetensors", "t3_mtl23ls_v2.safetensors",
    "t3_mtl23ls_v3.safetensors", "tokenizer.json", "ve.pt", "ve.safetensors",
]
CHATTERBOX_TURBO = [
    ".gitattributes", "README.md", "added_tokens.json", "conds.pt", "merges.txt", "s3gen.safetensors",
    "s3gen_meanflow.safetensors", "special_tokens_map.json", "t3_turbo_v1.safetensors", "t3_turbo_v1.yaml",
    "tokenizer_config.json", "ve.safetensors", "vocab.json",
]
COSYVOICE3 = [
    ".gitattributes", "CosyVoice-BlankEN/config.json", "CosyVoice-BlankEN/generation_config.json",
    "CosyVoice-BlankEN/merges.txt", "CosyVoice-BlankEN/model.safetensors", "CosyVoice-BlankEN/tokenizer_config.json",
    "CosyVoice-BlankEN/vocab.json", "README.md", "asset/dingding.png", "campplus.onnx", "config.json",
    "configuration.json", "cosyvoice3.yaml", "flow.decoder.estimator.fp32.onnx", "flow.pt", "hift.pt", "llm.pt",
    "llm.rl.pt", "speech_tokenizer_v3.batch.onnx", "speech_tokenizer_v3.onnx",
]
COSYVOICE3_TOKENIZER = [
    "CosyVoice-BlankEN/config.json", "CosyVoice-BlankEN/generation_config.json", "CosyVoice-BlankEN/merges.txt",
    "CosyVoice-BlankEN/tokenizer_config.json", "CosyVoice-BlankEN/vocab.json",
]
VJEPA2 = [
    ".gitattributes", "README.md", "config.json", "model.safetensors", "notebook.ipynb", "notebook_finetuning.ipynb",
    "original/model.pth", "video_preprocessor_config.json",
]


class _IncompleteError(Exception):
    """huggingface_hub 2.x's ``IncompleteSnapshotError``: an offline look-up that knows the
    cached snapshot lacks files, and names it."""

    def __init__(self, snapshot_path: str):
        super().__init__(f"{snapshot_path} is incomplete")
        self.snapshot_path = snapshot_path


class _Hub:
    """``snapshot_download`` over a repo's files (a list, or names to contents),
    into an empty cache. A download writes the files its patterns select into
    the folder of its revision, the repo's ``head`` commit unless it names one,
    moving ``main`` to that commit; with ``offline`` it fails. An offline
    look-up returns ``main``'s folder as it is (huggingface_hub without a
    cached tree listing), or with ``knows_tree`` raises, naming the folder, when
    it lacks a selected file; or finds nothing."""

    def __init__(self, root: Path, files):
        self.root, self.fetched, self.head = root, set(), "a" * 40
        self.files = files if isinstance(files, dict) else dict.fromkeys(files, "")
        self.offline = self.knows_tree = False

    def __call__(self, repo_id, cache_dir=None, allow_patterns=None, ignore_patterns=None,
                 local_files_only=False, revision=None, **_):
        from huggingface_hub.errors import LocalEntryNotFoundError
        from huggingface_hub.utils import filter_repo_objects

        repo = self.root / repo_id.replace("/", "--")
        selected = list(filter_repo_objects(self.files, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns))
        if local_files_only or self.offline:
            if self.offline and not local_files_only or not (repo / "main").is_file():
                raise LocalEntryNotFoundError(f"{repo_id} is not in the cache")
            snapshot = repo / (repo / "main").read_text()
            if self.knows_tree and not all((snapshot / name).is_file() for name in selected):
                raise _IncompleteError(str(snapshot))
            return str(snapshot)
        snapshot = repo / (revision or self.head)
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in selected:
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).write_text(self.files[name])
            self.fetched.add(name)
        if revision is None:
            (repo / "main").write_text(snapshot.name)
        return str(snapshot)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    import huggingface_hub

    def make(files) -> _Hub:
        fake = _Hub(tmp_path, files)
        monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
        return fake

    return make


def _check(hub: _Hub, reads) -> None:
    assert set(reads) <= hub.fetched, f"not downloaded: {sorted(set(reads) - hub.fetched)}"
    unread = sorted(name for name in hub.fetched - set(reads) if name.endswith(WEIGHTS))
    assert not unread, f"downloaded, never read: {unread}"


@pytest.mark.parametrize("files,reads", [
    (WHISPER_V3, WHISPER_READS),
    (SHARDED, list(SHARDED)[:4]),
    (RENAMED, list(RENAMED)[:4]),
], ids=["whisper-large-v3", "sharded-fine-tune", "fine-tune-with-its-own-shard-names"])
def test_whisper(hub, files, reads):
    from mstar.model.whisper.whisper_model import _resolve_local_hf_snapshot

    fake = hub(files)
    _resolve_local_hf_snapshot("openai/whisper-large-v3")
    _check(fake, reads)


@pytest.mark.parametrize("vocabulary", ["tiktoken.model", "tokenizer.model", "vocab.tiktoken"])
def test_a_tokenizer_saved_in_another_format_comes_along(hub, monkeypatch, vocabulary):
    """A fine-tune's tokenizer may keep its vocabulary in a SentencePiece or
    tiktoken file, which transformers loads as well as JSON."""
    from mstar.model.chatterbox.chatterbox_model import ChatterboxModel
    from mstar.model.cosyvoice3.cosyvoice3_model import CosyVoice3Model
    from mstar.model.whisper.whisper_model import _resolve_local_hf_snapshot

    monkeypatch.setattr(ChatterboxModel, "_build_text_tokenizer", lambda self: None)
    monkeypatch.setattr(CosyVoice3Model, "_build_text_tokenizer", lambda self: None)
    whisper = hub([*WHISPER_V3, vocabulary])
    _resolve_local_hf_snapshot("org/whisper-fine-tune")
    assert vocabulary in whisper.fetched
    turbo = hub([*CHATTERBOX_TURBO, vocabulary])
    ChatterboxModel("org/chatterbox-turbo-fine-tune", variant="turbo")
    assert vocabulary in turbo.fetched
    cosyvoice3 = hub([*COSYVOICE3, f"CosyVoice-BlankEN/{vocabulary}"])
    CosyVoice3Model("org/cosyvoice3-fine-tune")
    assert f"CosyVoice-BlankEN/{vocabulary}" in cosyvoice3.fetched


@pytest.mark.parametrize("repo,case", [
    ("black-forest-labs/FLUX.2-klein-4B", KLEIN_4B), ("black-forest-labs/FLUX.2-klein-9B", KLEIN_9B),
], ids=["4B", "9B"])
def test_flux2_klein(hub, repo, case):
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    fake = hub(case[0])
    assert Flux2KleinModel(model_path_hf=repo, skip_weight_loading=True).snapshot.is_dir()
    _check(fake, case[1])


def test_flux2_klein_fetches_shards_an_index_names_outside_its_folder(hub):
    """And the quantization config beside them, which the weight reader checks."""
    from mstar.model.flux2_klein.flux2_klein_model import Flux2KleinModel

    files = dict(KLEIN_4B[0])
    files["transformer/diffusion_pytorch_model.safetensors.index.json"] = _index("../shared/dit.safetensors")
    files["shared/dit.safetensors"] = files["shared/hf_quant_config.json"] = ""
    hub(files)
    snapshot = Flux2KleinModel(model_path_hf="org/klein-fine-tune", skip_weight_loading=True).snapshot
    assert (snapshot / "shared/dit.safetensors").is_file() and (snapshot / "shared/hf_quant_config.json").is_file()


@pytest.mark.parametrize("key,files,reads", [
    ("chatterbox", CHATTERBOX, ["t3_cfg.safetensors", "s3gen.safetensors", "ve.safetensors", "conds.pt",
                                "tokenizer.json"]),
    ("chatterbox_multilingual", CHATTERBOX, ["t3_mtl23ls_v2.safetensors", "s3gen.safetensors", "ve.safetensors",
                                             "conds.pt", "grapheme_mtl_merged_expanded_v1.json", "Cangjie5_TC.json"]),
    ("chatterbox_turbo", CHATTERBOX_TURBO, [
        "t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors", "ve.safetensors", "conds.pt", "vocab.json",
        "merges.txt", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    ]),
])
def test_chatterbox(hub, monkeypatch, key, files, reads):
    from mstar.model.chatterbox.chatterbox_model import ChatterboxModel
    from mstar.model.registry import HF_MODELS

    monkeypatch.setattr(ChatterboxModel, "_build_text_tokenizer", lambda self: None)
    fake = hub(files)
    ChatterboxModel(**HF_MODELS[key])
    _check(fake, reads)


@pytest.mark.parametrize("knows_tree", [False, True], ids=["returns-the-folder", "raises-naming-it"])
@pytest.mark.parametrize("moved", [False, True], ids=["same-revision", "main-moved-between"])
def test_a_variant_sharing_a_cached_snapshot_completes_it_at_its_revision(hub, monkeypatch, moved, knows_tree):
    """chatterbox and chatterbox_multilingual share a repo. What one cached lacks
    the other's T3 weights, and the offline look-up must not stop there, however
    huggingface_hub reports the gap; the download completes the cached revision,
    even after the repo's main moved."""
    from mstar.model.chatterbox.chatterbox_model import ChatterboxModel
    from mstar.model.registry import HF_MODELS

    monkeypatch.setattr(ChatterboxModel, "_build_text_tokenizer", lambda self: None)
    fake = hub(CHATTERBOX)
    fake.knows_tree = knows_tree
    english = Path(ChatterboxModel(**HF_MODELS["chatterbox"]).local_dir)
    assert not (english / "t3_mtl23ls_v2.safetensors").exists()
    if moved:
        fake.head = "b" * 40
    multilingual = Path(ChatterboxModel(**HF_MODELS["chatterbox_multilingual"]).local_dir)
    assert multilingual == english
    assert (english / "t3_mtl23ls_v2.safetensors").is_file() and (english / "t3_cfg.safetensors").is_file()


def test_an_offline_worker_keeps_the_cached_snapshot_it_cannot_complete(hub, monkeypatch, caplog):
    """A worker that opens only some of the files (one node of a split deployment)
    starts from what is cached, as before; a node fails on a file it opens."""
    from mstar.model.chatterbox.chatterbox_model import ChatterboxModel
    from mstar.model.registry import HF_MODELS

    monkeypatch.setattr(ChatterboxModel, "_build_text_tokenizer", lambda self: None)
    fake = hub(CHATTERBOX)
    english = ChatterboxModel(**HF_MODELS["chatterbox"]).local_dir
    fake.offline = True
    with caplog.at_level(logging.WARNING):
        assert ChatterboxModel(**HF_MODELS["chatterbox_multilingual"]).local_dir == english
    assert "t3_mtl23ls_v2.safetensors" in caplog.text


@pytest.mark.parametrize("llm_weights", [None, "llm.rl.pt", "./llm.rl.pt"])
def test_cosyvoice3(hub, monkeypatch, llm_weights):
    from mstar.model.cosyvoice3.cosyvoice3_model import CosyVoice3Model
    from mstar.model.registry import HF_MODELS

    monkeypatch.setattr(CosyVoice3Model, "_build_text_tokenizer", lambda self: None)
    fake = hub(COSYVOICE3)
    CosyVoice3Model(**HF_MODELS["cosyvoice3"], llm_weights=llm_weights)
    _check(fake, ["llm.rl.pt" if llm_weights else "llm.pt", "flow.pt", "hift.pt", "speech_tokenizer_v3.onnx",
                  "campplus.onnx", *COSYVOICE3_TOKENIZER])


def test_cosyvoice3_takes_a_tokenizer_saved_as_one_file(hub, monkeypatch):
    from mstar.model.cosyvoice3.cosyvoice3_model import CosyVoice3Model

    monkeypatch.setattr(CosyVoice3Model, "_build_text_tokenizer", lambda self: None)
    split = ("CosyVoice-BlankEN/vocab.json", "CosyVoice-BlankEN/merges.txt")
    files = [name for name in COSYVOICE3 if name not in split]
    fake = hub([*files, "CosyVoice-BlankEN/tokenizer.json"])
    model = CosyVoice3Model("org/cosyvoice3-fine-tune")
    assert (Path(model.local_dir) / "CosyVoice-BlankEN/tokenizer.json").is_file()
    assert "CosyVoice-BlankEN/tokenizer.json" in fake.fetched


def test_vjepa2(hub):
    from mstar.model.vjepa2.weight_loader import download_vjepa2_snapshot

    fake = hub(VJEPA2)
    download_vjepa2_snapshot("facebook/vjepa2-vitl-fpc64-256")
    # the video processor's config is read by repo id too, apart from the snapshot
    _check(fake, ["config.json", "model.safetensors", "video_preprocessor_config.json"])
