"""What a worker builds for the nodes its config serves from an endpoint (``EngineManager.build``).

A node an ``external:`` block names keeps its place in the model's graph, and its worker builds an
``ExternalSubmodule`` for it in place of the model's submodule, and one ``ExternalStream`` per endpoint in place of
the node's declared state (KV cache, sampler, ...). The rest of the deployment is untouched: the conductor, the
other workers and the API server see the model as it is.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from mstar.engine.resources.spec import NodeResourceSpec
from mstar.integrations.external.config import ExternalEndpoint
from mstar.integrations.external.resource import ExternalStreamSpec
from mstar.integrations.external.submodule import ExternalSubmodule, external_walks

# the stream resource's key, numbered per endpoint
STREAM_KEY = "external_stream"


def external_serving(
    model, endpoints: Mapping[str, ExternalEndpoint], node_names: Collection[str], specs: Sequence[NodeResourceSpec],
) -> tuple[dict[str, ExternalSubmodule], list[NodeResourceSpec]]:
    """This worker's external nodes' submodules, and ``specs`` without the resources those nodes declare, with one
    stream resource per endpoint in their place. Nodes that name one endpoint share its stream resource, and with it
    its ``max_in_flight``. A walk an endpoint can't serve raises ``ExternalConfigError`` (`external_walks`)."""
    mine = sorted(set(endpoints) & set(node_names))
    if not mine:
        return {}, list(specs)
    keys: dict[ExternalEndpoint, str] = {}
    key_of: dict[str, str] = {}
    for node in mine:
        key_of[node] = keys.setdefault(endpoints[node], f"{STREAM_KEY}{len(keys) or ''}")
    # The model's state for these nodes isn't built here, nor anything that reads it. A worker that hosts an
    # external node hosts no other (`external_endpoints` refuses a shared rank), so nothing local loses a resource.
    dropped = {spec.resource_key for spec in specs if set(spec.nodes) & set(mine)}
    while True:
        more = {spec.resource_key for spec in specs if spec.resource_key not in dropped and spec.depends_on() & dropped}
        if not more:
            break
        dropped |= more
    kept = [spec for spec in specs if spec.resource_key not in dropped]
    streams = [
        ExternalStreamSpec(key, {node for node in mine if key_of[node] == key}, endpoint)
        for endpoint, key in keys.items()
    ]
    submodules = {node: ExternalSubmodule(node, key_of[node], external_walks(model, node)) for node in mine}
    return submodules, [*kept, *streams]
