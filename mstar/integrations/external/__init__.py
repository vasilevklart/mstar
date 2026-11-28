"""Serve a graph node from someone else's engine over an OpenAI-compatible API.

For vendors that expose no device to run M* on (Cerebras, Groq, SambaNova and
similar), the only way in is as a client: a node whose tokens come from a
streaming ``/v1/completions`` or ``/v1/chat/completions`` endpoint instead of a
forward pass. ``docs/design/external_engine_node.md`` has the design.

- ``config``: the ``external:`` block of a node group, read and checked.
- ``openai_stream``: one streaming request, its chunks, usage and failures.
- ``streams``: the per-request streams a node keeps in flight, polled without
  blocking, cancelled on request removal, retried only before the first output.
- ``resource``: the node's one resource, which runs those streams through the
  resource lifecycle (budget, the stream started at the prompt step's first
  admit, readiness from what landed, cancel on removal).
- ``submodule``: the node's submodule, which emits the landed tokens on the
  model's walks and ends the loop on the last.
- ``serving``: what a worker builds for its external nodes in place of the
  model's (``EngineManager.build``).

``config`` is light and imported by the worker for every deployment; the rest
requires ``aiohttp`` and is imported only where a config names an external node.
"""
