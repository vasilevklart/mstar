"""The submodule a worker builds for a node an ``external:`` block names, in place of the model's own.

It has no weights and runs no layers. Its step declares one ``ExternalStep`` for the node's stream resource
(``resource.py``): the prompt's token ids and the request's sampling settings on a prompt walk, nothing on a walk of
the reply loop. Its forward copies the token the resource planned for each row onto every output the walk sends the
node's token on, and its stop check ends the row's loop (or, on the prompt walk, its partition) on the token the
resource marked last.

The node keeps its place in the model's graph, so what it can serve is read off the model's walks
(``external_walks``): it takes token ids and emits token ids, one per step. A walk that feeds it another node's
tensors (a vision tower's embeddings), or sends its output to another node (a talker), is refused at startup:
these endpoints take text and token ids, not hidden states.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from mstar.communication.tensor_store import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.resources import SubmoduleStep
from mstar.graph.special_destinations import EMIT_TO_CLIENT, EMPTY_DESTINATION
from mstar.integrations.external.config import ExternalConfigError
from mstar.integrations.external.openai_stream import SamplingSettings
from mstar.integrations.external.resource import ExternalStep
from mstar.model.submodule_base import (
    END_PARTITION,
    BatchedModelOutput,
    HostRows,
    InputSeqLenInfo,
    ModelInputsFromEngine,
    NodeInputs,
    NodeSubmodule,
    chunk_loop_name,
    chunk_tick_name,
)

# the stop buffer that says whether a row's token is its last
LAST_TOKEN = "external_last"
# where a prompt row's ids ride from prepare_inputs to declare_step
PROMPT_IDS = "prompt_ids"

# Sampler settings an endpoint takes past OpenAI's own, as vLLM names them, with the value that means "off": sent
# only when a request turns one on, so a plain request carries none of them.
_EXTENSIONS = {"top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0, "min_tokens": 0, "ignore_eos": False}
# M*'s own sampler details no endpoint takes, with the value that leaves them out
_REFUSED = {
    "return_logprobs": (False, "log-probs (the node returns none yet)"),
    "repetition_window": (0, "a repetition_window"),
    "penalize_prompt": (True, "penalize_prompt false"),
    "top_p_first": (False, "top_p_first"),
    "top_p_min_keep": (1, "top_p_min_keep"),
}


@dataclass(frozen=True)
class ExternalWalk:
    """What the node does in one walk of the model's graph."""

    # the walk hands the node the request's prompt; False on a walk inside the reply loop
    prompt: bool
    # the loop a row's last token ends, or None on a prompt walk, whose last token ends the partition
    loop: str | None
    # the signal the node reads its token ids from
    token_input: str
    # the output signals that carry the node's token
    outputs: tuple[str, ...]


def external_walks(model, node: str) -> dict[str, ExternalWalk]:
    """``node``'s walks in ``model``'s graph, or ``ExternalConfigError`` for one an endpoint can't serve."""
    walks: dict[str, ExternalWalk] = {}
    for walk, section in model.get_graph_walk_graphs().items():
        nodes = section.get_nodes()
        me = nodes.get(node)
        if me is None:
            continue
        tick = chunk_tick_name(node, walk)
        for name, other in sorted(nodes.items()):
            fed = sorted(edge.name for edge in other.outputs if edge.next_node == node and name != node)
            if fed:
                raise ExternalConfigError(
                    f"node {node!r} is external, but walk {walk!r} feeds it {fed} from node {name!r}: an endpoint "
                    "takes token ids, not another node's tensors"
                )
        # A loop around the node (its chunk loop) carries the node's edges, while the body names them to nowhere:
        # the body's names are what the forward emits, and every edge, the loop's too, has to carry a token.
        around = [loop for loop in section.get_loops().values() if node in loop.get_nodes()]
        carried = [edge for loop in around for edge in (*loop.outputs, *loop.accumulated_outputs)]
        for edge in (*me.outputs, *carried):
            if edge.name == tick or edge.next_node in (node, EMPTY_DESTINATION) or (
                edge.next_node == EMIT_TO_CLIENT and edge.output_modality == "text"
            ):
                continue
            where = "the client" if edge.next_node == EMIT_TO_CLIENT else f"node {edge.next_node!r}"
            raise ExternalConfigError(
                f"node {node!r} is external, but walk {walk!r} sends its {edge.name!r} to {where}: an endpoint "
                "returns token ids, not tensors for another node"
            )
        outputs = [edge.name for edge in me.outputs if edge.name != tick]
        inputs = sorted(set(me.input_names) - {tick})
        if len(inputs) != 1:
            raise ExternalConfigError(
                f"node {node!r} is external, but walk {walk!r} gives it the inputs {inputs}; it takes one, the "
                "token ids"
            )
        loops = sorted(loop.name for loop in around if loop.name != chunk_loop_name(node, walk))
        if len(loops) > 1:
            raise ExternalConfigError(f"node {node!r} is external, but walk {walk!r} runs it in loops {loops}")
        walks[walk] = ExternalWalk(
            prompt=not loops, loop=loops[0] if loops else None, token_input=inputs[0], outputs=tuple(outputs),
        )
    if not any(w.prompt for w in walks.values()):
        raise ExternalConfigError(f"node {node!r} is external, but no walk hands it a prompt")
    return walks


def _sampler_config(info: CurrentForwardPassInfo) -> Any:
    """The request's sampler settings (``SampleSettings`` or ``SamplingReqConfig``): the one resource config that
    carries a temperature."""
    return next((c for c in info.resource_configs.values() if hasattr(c, "temperature")), None)


def refused_settings(info: CurrentForwardPassInfo) -> str | None:
    """Why the request's sampler settings can't go to an endpoint, or None."""
    config = _sampler_config(info)
    if config is None:
        return None
    refused = [what for key, (off, what) in _REFUSED.items() if getattr(config, key, off) != off]
    if refused:
        return f"an external node takes no {', '.join(refused)}"
    return None


def sampling_settings(info: CurrentForwardPassInfo) -> SamplingSettings:
    """The request's settings as the endpoint takes them: its token budget and seed, its temperature and top-p, and
    each vLLM-style extension it turned on."""
    config = _sampler_config(info)
    if config is None:
        return SamplingSettings(max_tokens=info.max_tokens, seed=info.random_seed)
    extra = tuple(
        (key, getattr(config, key)) for key, off in _EXTENSIONS.items() if getattr(config, key, off) != off
    )
    return SamplingSettings(
        max_tokens=info.max_tokens, temperature=float(config.temperature), top_p=float(config.top_p),
        seed=info.random_seed, extra=extra,
    )


class ExternalSubmodule(NodeSubmodule):
    """A node served by an endpoint: its forward emits the tokens its stream resource landed."""

    holds_model_state = False
    disable_torch_compile = True

    def __init__(self, node: str, resource_key: str, walks: Mapping[str, ExternalWalk]):
        super().__init__()
        self.node = node
        self.resource_key = resource_key
        self.walks = dict(walks)
        # every name a walk sends the token on: a step's rows may come from two walks (a combined walk)
        self._outputs = tuple(sorted({name for walk in self.walks.values() for name in walk.outputs}))

    def get_device(self) -> torch.device:
        return torch.device("cpu")

    def _walk(self, info: CurrentForwardPassInfo | None, graph_walk: str) -> ExternalWalk:
        walk = info.graph_walk if info is not None and info.graph_walk in self.walks else graph_walk
        return self.walks[walk]

    # Request lifecycle

    def on_request_added(self, request_id, request_info: CurrentForwardPassInfo) -> None:
        # refused before anything is sent, never dropped: the request fails with this message
        reason = refused_settings(request_info)
        if reason is not None:
            raise ValueError(reason)

    # Inputs

    def get_input_sequence_len(self, graph_walk, fwd_info, inputs, **kwargs) -> InputSeqLenInfo | None:
        walk = self._walk(fwd_info, graph_walk)
        if not walk.prompt:
            return None
        return InputSeqLenInfo(sum(t.numel() for t in inputs.get(walk.token_input, ())))

    def prepare_inputs(self, graph_walk, fwd_info, inputs: NameToTensorList, **kwargs) -> NodeInputs:
        walk = self._walk(fwd_info, graph_walk)
        if not walk.prompt:
            # a reply step's token comes from the stream; the routed one is the token it emitted last
            return NodeInputs(input_seq_len=1)
        tensors = inputs.get(walk.token_input) or []
        if not tensors:
            raise ValueError(f"external node {self.node!r}: the prompt step carries no {walk.token_input!r}")
        ids = torch.cat([t.reshape(-1) for t in tensors]).to("cpu", torch.long)
        return NodeInputs(tensor_inputs={PROMPT_IDS: ids}, input_seq_len=ids.numel())

    def declare_step(
        self, graph_walk: str, request_ids: Sequence, inputs: Sequence[NodeInputs], slot_lease=None,
        piecewise_leases=None, per_request_info: Mapping | None = None, **kwargs,
    ) -> SubmoduleStep:
        prompts, settings = {}, {}
        for rid, row in zip(request_ids, inputs, strict=True):
            ids = row.tensor_inputs.get(PROMPT_IDS)
            if ids is None:
                continue
            info = (per_request_info or {}).get(rid)
            if info is None:
                raise ValueError(f"external node {self.node!r}: no request info for prompt row {rid}")
            prompts[rid] = ids.tolist()
            settings[rid] = sampling_settings(info)
        return SubmoduleStep(steps={self.resource_key: ExternalStep(prompts=prompts, settings=settings)})

    # Forward

    def preprocess(self, graph_walk, engine_inputs, inputs) -> dict:
        return {}

    def can_batch(self, batch, model_inputs) -> bool:
        return True

    def forward_batched(self, graph_walk: str, engine_inputs: ModelInputsFromEngine, **kwargs) -> BatchedModelOutput:
        plan = engine_inputs.step.ctx.plan_results[self.resource_key]
        tokens = plan.token_ids
        last = torch.tensor(plan.last, dtype=torch.long)
        return BatchedModelOutput(
            row_outputs=dict.fromkeys(self._outputs, tokens),
            check_stop_buffers={**dict.fromkeys(self._outputs, tokens), LAST_TOKEN: last},
        )

    def forward(self, graph_walk: str, engine_inputs: ModelInputsFromEngine, **kwargs) -> BatchedModelOutput:
        return self.forward_batched(graph_walk, engine_inputs, **kwargs)

    # Stop

    def _stops(self, info: CurrentForwardPassInfo) -> set[str]:
        loop = self._walk(info, info.graph_walk).loop
        return {END_PARTITION} if loop is None else {loop}

    def check_stop(self, request_id, request_info: CurrentForwardPassInfo, outputs) -> set[str]:
        if LAST_TOKEN not in outputs:
            return set()
        last = outputs[LAST_TOKEN][0].reshape(-1)[0].item()
        return self._stops(request_info) if last else set()

    def check_stop_batched(self, request_ids, request_infos, host_rows: HostRows) -> dict[Any, set[str]] | None:
        pairs = host_rows.first_values(LAST_TOKEN, request_ids)
        if pairs is None:
            return None
        return {rid: self._stops(request_infos[rid]) for rid, last in pairs if last}
