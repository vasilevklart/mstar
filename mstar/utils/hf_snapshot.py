"""Resolving a Hugging Face repo id to a local snapshot directory.

Not model-specific: every model that reads a pipeline snapshot's component
configs needs it, so it lives here rather than in one model's config module.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Sequence
from pathlib import Path

# The files a transformers tokenizer may load from a folder: its configs and vocabulary
# (JSON, BPE merges, a SentencePiece or tiktoken model) and a chat template.
TOKENIZER_PATTERNS = ("*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja")


def resolve_snapshot_dir(
    model_path_hf: str, cache_dir: str | None = None, allow_patterns: list[str] | None = None,
    indexes: Sequence[str] = (),
) -> Path:
    """Local snapshot directory of a pipeline repo: a local path is used as-is,
    a hub id resolves through the HF cache (configs + weights of every
    component, offline when ``HF_HUB_OFFLINE`` is set).

    ``allow_patterns`` limits a download to the components the model serves, for
    repos that ship alternatives (a second transformer, a prompt enhancer) the
    deployment never loads; the shards each of ``indexes`` names come too
    (`fetch_index_shards`)."""
    local = Path(model_path_hf)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(model_path_hf, cache_dir=cache_dir, allow_patterns=allow_patterns))
    fetch_index_shards(model_path_hf, snapshot, cache_dir, indexes)
    return snapshot


def fetch_index_shards(repo_id: str, snapshot: str | Path, cache_dir: str | None, indexes: Sequence[str]) -> None:
    """Download the shards a hub snapshot's safetensors ``indexes`` (paths in it)
    name and it lacks: a checkpoint saved under other names than Hugging Face's
    standard ``model-00001-of-00002.safetensors``, which a download's patterns
    don't foresee. They come at the snapshot's revision, the commit its folder
    is named for."""
    snapshot = Path(snapshot)
    missing = set()
    for index in indexes:
        if not (snapshot / index).is_file():
            continue
        with open(snapshot / index) as f:
            shards = set(json.load(f).get("weight_map", {}).values())
        folder = os.path.dirname(index)
        missing |= {
            os.path.normpath(os.path.join(folder, shard)) for shard in shards
            if not (snapshot / folder / shard).is_file()
        }
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id, cache_dir=cache_dir, revision=snapshot.name,
            allow_patterns=[glob.escape(shard) for shard in sorted(missing)],
        )
