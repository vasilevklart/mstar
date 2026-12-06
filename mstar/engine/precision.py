"""Each node's precision policy, declared by the model and fixed at load.

``NodePrecision`` says how a node's numbers are stored and computed: the dtype
its params are cast to, which of its modules stay fp32, and whether its forward
runs under autocast. The engine applies it at load and in every forward,
warm-up and capture; there is no model-wide dtype.
"""
from __future__ import annotations

import fnmatch
import weakref
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from mstar.engine.resources.spec import parse_yaml_dtype, require_unscaled_dtype

if TYPE_CHECKING:
    from mstar.model.base import Model


@dataclass(frozen=True)
class NodePrecision:
    # None keeps the dtype the node was built in
    param_dtype: torch.dtype | None
    # fnmatch globs on the node's module, param or buffer names; a matched
    # module stays fp32 with everything under it
    fp32_modules: tuple[str, ...] = ()
    # wrap the forward in torch.amp.autocast(param_dtype), or in the dtype given
    # (a node that keeps its build dtypes but autocasts); off, every op runs in
    # its inputs' dtypes and any fp32 the model needs is explicit
    autocast: bool | torch.dtype = False

    def __post_init__(self):
        if isinstance(self.fp32_modules, str):
            raise TypeError(f"fp32_modules is a tuple of globs, not the string {self.fp32_modules!r}")
        object.__setattr__(self, "fp32_modules", tuple(self.fp32_modules))
        if self.autocast is True and self.param_dtype is None:
            raise ValueError("autocast needs a param_dtype, or a dtype of its own, to autocast in")
        if isinstance(self.autocast, torch.dtype):
            require_unscaled_dtype(self.autocast, "autocast")
        if self.param_dtype is not None:
            require_unscaled_dtype(self.param_dtype, "param_dtype")

    @property
    def autocast_dtype(self) -> torch.dtype | None:
        """What the forward's autocast scope runs in; None runs it without one."""
        if isinstance(self.autocast, torch.dtype):
            return self.autocast
        return self.param_dtype if self.autocast else None

    @property
    def compute_dtype(self) -> torch.dtype | None:
        """The dtype the node computes in: its autocast dtype, else its param
        dtype; None for a node that keeps its build dtypes without autocast."""
        return self.autocast_dtype or self.param_dtype


def fp32_names(module: torch.nn.Module, globs: tuple[str, ...], at: str | None = None) -> set[str]:
    """Names of the modules, params and buffers ``globs`` match. A glob that
    matches nothing is an error: it would otherwise be a silently ineffective
    setting. With ``at``, ``module`` is the part of a node at that path: names are
    matched under it, at it and at the modules that hold it (a glob naming one of
    those pins all of the part, as it would in the whole node), and a glob that
    matches another part is no error here."""
    names = [name for name, _ in module.named_modules() if name]
    names += [name for name, _ in module.named_parameters()]
    names += [name for name, _ in module.named_buffers()]
    if at is not None:
        parts = at.split(".")
        holders = [".".join(parts[:i]) for i in range(1, len(parts))]
        names = holders + [at] + [f"{at}.{name}" for name in names]
    matched: set[str] = set()
    for glob in globs:
        hits = fnmatch.filter(names, glob)
        if not hits and at is None:
            raise ValueError(
                f"fp32_modules glob {glob!r} matches no module, param or buffer of "
                f"{type(module).__name__}"
            )
        matched.update(hits)
    return matched


def _target_dtypes(module: torch.nn.Module, precision: NodePrecision, at: str | None = None):
    """Each floating param and buffer with its owner, its name in the owner,
    its full name, and the dtype ``precision`` gives it (None: keep it).

    A tensor already in a quantized dtype (fp8, fp4: below 16 bits) is left out:
    a quant pass or a pre-quantized checkpoint put it there with its scales, and
    a cast would undo it."""
    islands = fp32_names(module, precision.fp32_modules, at)

    def pinned(name: str) -> bool:
        return any(name == top or name.startswith(top + ".") for top in islands)

    for prefix, child in module.named_modules():
        for kind in (child._parameters, child._buffers):
            for local, tensor in kind.items():
                if tensor is None or not tensor.is_floating_point() or tensor.dtype.itemsize < 2:
                    continue
                full = ".".join(part for part in (at, prefix, local) if part)
                yield child, kind, local, full, torch.float32 if pinned(full) else precision.param_dtype


def apply_precision(module: torch.nn.Module, precision: NodePrecision, at: str | None = None) -> torch.nn.Module:
    """Cast ``module``'s floating params and buffers to ``precision``, in place.

    Call it before the weights load, or use `materialize` on a meta module, so
    each param is allocated in its final dtype. ``at`` is as in `materialize`. A
    param keeps its identity (``.data`` is swapped), so attributes a loader hung
    on it survive, and a module's own ``_apply`` is not consulted.
    """
    for child, kind, local, _, dtype in list(_target_dtypes(module, precision, at)):
        _cast(child, kind, local, dtype)
    return module


def materialize(
    module: torch.nn.Module, precision: NodePrecision, device: torch.device | str, at: str | None = None,
) -> torch.nn.Module:
    """Allocate ``module``, built on the meta device, on ``device`` in the dtypes
    ``precision`` gives it, so the checkpoint loads into each param in its final
    dtype. ``at`` is ``module``'s path in the node when it is only a part of it,
    since the policy's globs name paths in the node."""
    return apply_precision(module, precision, at).to_empty(device=device)


def apply_loaded_precision(module: torch.nn.Module, precision: NodePrecision) -> torch.nn.Module:
    """`apply_precision` on a node whose weights have loaded. It only narrows."""
    targets = list(_target_dtypes(module, precision))
    widened = [
        f"{full} ({kind[local].dtype}, policy {dtype})"
        for _, kind, local, full, dtype in targets
        if dtype is not None and kind[local].dtype != dtype and kind[local].dtype.itemsize <= dtype.itemsize
    ]
    if widened:
        raise ValueError(
            f"{type(module).__name__} loaded tensors narrower than its precision gives them, and widening "
            f"them would keep their rounded values: {widened[:5]}{' ...' if len(widened) > 5 else ''}. "
            "The model has to allocate them in that dtype before the weights load (`materialize`), "
            "or the deployment's `nodes.<name>.precision` block must not widen them"
        )
    for child, kind, local, _, dtype in targets:
        _cast(child, kind, local, dtype)
    return module


def _cast(child: torch.nn.Module, kind: dict, local: str, dtype: torch.dtype | None) -> None:
    tensor = kind[local]
    if dtype is None or tensor.dtype == dtype:
        return
    if kind is child._parameters:
        tensor.data = tensor.data.to(dtype)
    else:
        kind[local] = tensor.to(dtype)


#: what the loads of one worker's nodes have cast: each tensor's key (`policy_dtypes`) to its first node, its
#: name there, its dtype, and a weak reference to the object whose id the key holds (the param, or a buffer's
#: module), so that a key whose object is gone, its id maybe reused, names nothing
ShareRecord = dict[tuple[int, ...], tuple[str, str, torch.dtype, weakref.ref]]


def policy_dtypes(
    module: torch.nn.Module, precision: NodePrecision,
) -> list[tuple[tuple[int, ...], str, torch.dtype, object]]:
    """Each floating param and buffer of ``module`` that ``precision`` casts, as
    a key for the tensor, its full name, its dtype and the object whose id the key
    holds. A param is keyed by its identity, which a cast keeps, and a buffer by
    its owner and its name there, so a tensor gives the same key under every name
    and in every node."""
    return [
        ((id(kind[local]),), full, dtype, kind[local]) if kind is child._parameters
        else ((id(child), local), full, dtype, child)
        for child, kind, local, full, dtype in _target_dtypes(module, precision)
        if dtype is not None
    ]


def _refuse_conflicting_shared_modules(
    name: str, submodule: torch.nn.Module, precision: NodePrecision, cast: ShareRecord,
) -> ShareRecord:
    """Refuse a tensor of ``name`` that a node loaded before it into ``cast``, or
    ``name`` under another of the tensor's names, gives another dtype. Checked
    before ``name`` is cast, since that cast would set the other node's numerics.
    Returns what ``name`` adds to ``cast`` once it has loaded, so a refused load
    leaves no entry for a retry to be refused against."""
    added: ShareRecord = {}
    for key, full, dtype, holder in policy_dtypes(submodule, precision):
        entry = cast.get(key)
        if entry is None or entry[3]() is not holder:  # none, or of an object since freed
            entry = added.setdefault(key, (name, full, dtype, weakref.ref(holder)))
        first, first_full, first_dtype, _ = entry
        if first_dtype != dtype:
            raise ValueError(
                f"{first_full} of node {first!r} and {full} of node {name!r} are one tensor, "
                f"which their precision policies give {first_dtype} and {dtype}"
            )
    return added


#: each model's record of the `load_node` calls that pass none, for as long as the model lives
_RECORDS: weakref.WeakKeyDictionary[Model, ShareRecord] = weakref.WeakKeyDictionary()


def load_node(
    model: Model, name: str, device: torch.device | str, precision: NodePrecision | None = None,
    cast: ShareRecord | None = None, **kwargs: Any,
) -> torch.nn.Module | None:
    """Node ``name`` of ``model``, loaded as `EngineManager.build` loads each node:
    ``model.get_submodule`` in ``precision`` (by default the model's policy for the
    node), moved to ``device``, refused where its policy has a glob that names
    nothing in the node or it shares a tensor with a node loaded before it into the
    same ``cast`` under another dtype, then cast to ``precision``
    (`apply_loaded_precision`, which refuses a widening). None where the model
    builds no submodule for the node.

    A caller outside the engine (a reference pipeline, a test) loads through this
    too. Its loads of one model share the model's own record unless it passes
    ``cast``, as the engine passes one per worker build. ``kwargs`` go to
    ``get_submodule``."""
    if precision is None:
        precision = model.get_node_precision(name)
    submodule = model.get_submodule(name, device, precision=precision, **kwargs)
    if submodule is None:
        return None
    submodule = submodule.to(device=device)
    record = _RECORDS.setdefault(model, {}) if cast is None else cast
    added = _refuse_conflicting_shared_modules(name, submodule, precision, record)
    # the one policy the load cast and every forward and capture use
    submodule = apply_loaded_precision(submodule, precision)
    record.update(added)
    return submodule


def refuse_legacy_autocast_yaml(model_config: Mapping[str, Any]) -> None:
    """The model-wide ``autocast_dtype`` key is gone; say what replaced it."""
    if "autocast_dtype" in model_config:
        raise ValueError(
            "top-level `autocast_dtype:` in the serving config is no longer read; "
            "set a node's precision instead, e.g.\n"
            "nodes:\n  LLM:\n    precision:\n      param_dtype: float32"
        )


_YAML_KEYS = {"param_dtype", "fp32_modules", "autocast"}


def apply_yaml_precision(
    precision: NodePrecision, node_name: str, block: Mapping[str, Any],
) -> NodePrecision:
    """A deployment's ``nodes.<name>.precision`` block over the model's policy.

    YAML may tighten but not loosen: it may turn autocast off but never on, add
    fp32 modules but not drop the model's, and change the param dtype only of a
    node that has one (None pins the dtype the node was built in).
    """
    unknown = sorted(block.keys() - _YAML_KEYS)
    if unknown:
        raise ValueError(
            f"nodes.{node_name}.precision: unknown key(s) {unknown}; accepted: {sorted(_YAML_KEYS)}"
        )
    updates: dict[str, Any] = {}
    if block.get("autocast") is not None:
        if block["autocast"] and not precision.autocast:
            raise ValueError(
                f"node {node_name!r} runs without autocast, so nodes.{node_name}.precision "
                "cannot turn it on"
            )
        if not block["autocast"]:
            updates["autocast"] = False
    if block.get("param_dtype") is not None:
        if precision.param_dtype is None:
            raise ValueError(
                f"node {node_name!r} keeps the dtype it was built in (param_dtype None), "
                f"so nodes.{node_name}.precision cannot set param_dtype"
            )
        updates["param_dtype"] = parse_yaml_dtype(block["param_dtype"])
    if block.get("fp32_modules"):
        extra = tuple(g for g in block["fp32_modules"] if g not in precision.fp32_modules)
        updates["fp32_modules"] = precision.fp32_modules + extra
    return replace(precision, **updates)


def yaml_precision_blocks(
    model_config: Mapping[str, Any], node_names: set[str],
) -> dict[str, Mapping[str, Any]]:
    """``nodes.<name>.precision`` per node, checking names and keys against
    ``node_names``, every node the deployment places."""
    nodes = model_config.get("nodes") or {}
    unknown = sorted(nodes.keys() - node_names)
    if unknown:
        raise ValueError(f"nodes: unknown node(s) {unknown}; the deployment places {sorted(node_names)}")
    blocks: dict[str, Mapping[str, Any]] = {}
    for name, node_block in nodes.items():
        extra = sorted((node_block or {}).keys() - {"precision"})
        if extra:
            raise ValueError(f"nodes.{name}: unknown key(s) {extra}; accepted: ['precision']")
        if (node_block or {}).get("precision"):
            blocks[name] = node_block["precision"]
    return blocks


def deployment_precisions(
    model: Model, model_config: Mapping[str, Any], node_names: Collection[str] = (),
) -> dict[str, NodePrecision]:
    """Every node the deployment places (its ``node_groups``, plus ``node_names``):
    the model's policy with the deployment's ``nodes.<name>.precision`` over it.

    Every node, not only a worker's own: a prefix-cache root names the precision
    its pages were written under, alike on every worker. The conductor runs this
    too, so a bad block fails before any worker starts."""
    refuse_legacy_autocast_yaml(model_config)
    groups = model_config.get("node_groups") or []
    placed = {name for group in groups for name in group.get("node_names", ())} | set(node_names)
    blocks = yaml_precision_blocks(model_config, placed)
    policies: dict[str, NodePrecision] = {}
    for name in sorted(placed):
        policies[name] = model.get_node_precision(name)
        if name in blocks:
            policies[name] = apply_yaml_precision(policies[name], name, blocks[name])
    return policies
