---
orphan: true
---

# External-engine nodes (design note, prototype)

Status: a prototype that serves end to end. `mstar/integrations/external/` holds the `external:` config block, the per-request streams, the node's resource (`ExternalStream`) and its submodule (`ExternalSubmodule`), and a worker that hosts a node the config names external builds those in place of the model's own. A CPU test serves a text-only Qwen3.5 whose LLM node is a fake OpenAI-compatible endpoint, through the API server, data worker, conductor and worker. Nothing has run against a live endpoint or on a GPU host; the last section lists what is left.

## The problem

Some inference hardware can't run M\* at all. Cerebras, Groq and SambaNova expose no device that PyTorch or a plugin can target. Their compilers and runtimes are their own, and the only public way in is an OpenAI-compatible HTTP API ([Cerebras](https://inference-docs.cerebras.ai/resources/openai.md), [Groq](https://console.groq.com/docs/openai), [SambaNova](https://docs.sambanova.ai/docs/en/models/sambacloud-models)). So they can't be a `Platform`: there is no torch device to resolve one from (`mstar/platforms/__init__.py`).

They can still serve one node of an M\* graph. A text LLM node takes token ids and returns token ids, and these endpoints take token ids and return tokens. Cerebras's `/v1/completions` takes "an array of tokens" as the prompt ([completions](https://inference-docs.cerebras.ai/api-reference/completions.md)), so M\* keeps its own chat template and tokenizer. The node's upstream and downstream (a vision tower before it, a TTS model after it) stay on local GPUs and see no difference.

## Where it plugs in

The node keeps its name and its place in the model's graph. Only the deployment config changes (invariant 8):

```yaml
model: qwen3_8_27b
model_kwargs:
  # text-only: config.json without `vision_config`, since the vision walk feeds the LLM embeddings
  model_path_hf: /path/to/qwen3.8-27b-text-only
node_groups:
  - node_names: [LLM]
    ranks: [0]
    external:
      base_url: https://api.cerebras.ai/v1
      model: qwen-3.8-27b
      adapter: openai_completions      # token ids in; openai_chat sends messages
      api_key_env: CEREBRAS_API_KEY    # the key never goes in the YAML
      max_in_flight: 16
```

Rank 0 is an ordinary worker. It runs the usual control mesh, graph runtime and micro-scheduler, and receives the node's inputs over the usual tensor transport. What changes is what that worker builds for `LLM` (`mstar/integrations/external/serving.py`, called from `EngineManager.build`):

| Layer | Local node | External node |
| --- | --- | --- |
| Submodule | the model's own (`Model.get_submodule`), with weights | one generic `ExternalSubmodule`, no weights, chosen because the config names the node `external` |
| Resources | the model's declared state: paged KV, sampler, … | one resource per endpoint, `ExternalStream`, that owns each request's HTTP stream |
| Forward | the model's layers | a copy of the token the resource landed for each row, on every output the walk sends the node's token on |
| Device | a GPU | none. The worker runs on CPU in a CPU-only deployment; on a GPU host it still claims a GPU (see "What is left") |

The model's graph walks, `process_prompt`, tokenizer and output handling don't change, and neither do the conductor, the API server or the other workers. The node emits its tokens on the same edges the local node would, so they reach the client through the same `emit_to_client` path and the same detokenizer. What the node does in each walk is read off the model's graph (`external_walks`): a walk outside any loop but its chunk loop hands it the prompt, a walk inside a loop is the reply, and each walk's output edges carry its token. The engine binds the node none of the model's declared state and none of its rebuild policies, and a worker that runs only external nodes resolves no checkpoint, so it never downloads weights (`NodeSubmodule.holds_model_state`). The worker turns async scheduling off for the node (only a readiness scan says a token has landed, so there is no step to run ahead), never chunks its prompt, and binds the streams' wake-up to its `EventWakeup`.

### Why a resource, and not I/O in the forward

Invariant 3 rules out I/O in a forward, and invariant 1 says a schedulable condition must be backpressure, not an exception. The resource lifecycle already has a hook for "data for this row is arriving from elsewhere": `Resource.admit_retrieve` is how a decode node waits for a KV transfer from a prefill worker, and the micro-scheduler asks it on every scan of a graph-ready row (`MicroScheduler._scan_ready` → `Admission.check_ready` → `Engine.check_ready` → `StepRunner.admit_retrieve`). The remote stream is the same thing with a longer tail. Each request lifecycle call maps onto one call in `mstar/integrations/external/streams.py`:

| Resource hook (`mstar/engine/resources/base.py`) | `ExternalStream` (`resource.py`) |
| --- | --- |
| `ask` / `reserve` / `grew_since` | the `max_in_flight` budget: past it the request queues, as it would for KV pages, and starts when one ahead of it is removed |
| `admit` of a step that carries the prompt (`ExternalStep.prompts`), for a row with no stream yet | `start(rid, prompt_ids, settings)`, then a refusal that is not terminal (`StreamStarted`), so the worker re-queues the step (see "The prompt step") |
| `admit_retrieve` | `poll(rid)`: not ready until a token can be emitted; a terminal outcome when the stream failed |
| `plan` | the token each row emits and whether it is the row's last (`ExternalPlan`) |
| `commit` | takes that token off the row |
| `remove_request` | `cancel(rid)` |

The requests run on an event loop of their own thread, so the worker's loop never waits on the network. That thread calls back (`ExternalStreams.on_change`, `ExternalStream.bind_wake`) when output lands or a request ends.

A token is emitted only once the token after it has landed or the stream has ended. Endpoints send the finish reason in an event of their own after the last token, so this is what lets the step that emits the last token know it is the last, and the stop check end the loop there instead of on a step with nothing to emit. It costs one event of latency per token.

### The prompt step

A decoder's prompt step (`prefill_text`) emits the reply's first token, and the model counts on it: the walk persists `new_token` for the decode walk to start from (`media_walks`), the decode loop's cap is `max_output_tokens - 1` (`get_loop_caps`), and a stop token or a one-token budget at the prompt step ends the partition (`TokenStop.prefill_walks`). The endpoint's first token only exists once its stream has started, and a resource sees a step's prompt ids only from that step's admit on: `admit_retrieve` runs before the step is declared, and `CurrentForwardPassInfo` carries no prompt ids.

What is built: the first admit of a prompt step starts the stream of each row that has none and refuses the step with `StreamStarted`, which is not terminal. The worker re-queues a step refused that way, as it does for any retryable refusal (`Admission.requeue`), and declares it again when the row is scanned ready. The row now has a stream, so `admit_retrieve` holds it back until its first token lands, and the re-declared prompt step plans and commits that token like a decode step. The node's prompt step then emits the first token, as a local prefill does, and the model's walks, loop caps, stop checks and usage hold unchanged. It changes no shared code. What it costs is one refused admit per request: the step is declared twice, any decode rows batched beside it (a combined walk) wait one more scan, and the runner logs a warning and the worker an info line for the refusal.

The alternative, for the reviewer to weigh: the node's prompt step emits nothing, and the first token comes from the first decode step. The resource would start the stream at the prompt step's commit. It needs a step that sends no token on the persisted `new_token` edge, either no output for the row or a zero-token span (`spanned_outputs`), and that empty output to reach the client and the decode walk's input as nothing. It also needs a loop cap one higher for an external node, since the decode loop would carry every token, and the prompt step's END_PARTITION on a one-token reply would move to the loop. That is shared code in the worker's output path, the conductor's loop caps and the token stop.

A third shape, if the refusal reads as a misuse of admission: let `admit` answer "admitted, not ready" and have the engine re-queue the step without logging a refusal. Today `Engine._exec_single` runs a step whose admit says not ready.

### What it streams

One API call yields one stream of many tokens. In M\* terms that is an autoregressive loop on the node, the same `prefill` then `decode` walks the model already has, where a decode step runs as soon as at least one token has landed for the row. The graph runtime already expresses this: a loop node that isn't ready doesn't step, and `check_stop` ends the loop. From reading the runtime and the scheduler, no change to `rust/` is needed for this (invariant 5).

Endpoints send several tokens per event: Cerebras says so ([designing for Cerebras](https://inference-docs.cerebras.ai/resources/designing-for-cerebras.md)), and the client lands every token of an event in order. The first version emits one token per decode step, which keeps the client path unchanged. Its cost is one worker step per token. At a few thousand tokens a second per user, a step's CPU overhead may cap the node below the endpoint's rate. Emitting a row's landed tokens as a span in one step, as speculative decoding does (`spanned_outputs`), is the fix if the measurement says so.

In `openai_completions` mode the node needs token ids back, not text. The client reads `token_ids` off each choice when an endpoint sends them; recent vLLM releases do when the request sets `return_token_ids`, so the per-vendor table below also has to say which request field asks for them. Cerebras documents a `return_raw_tokens` flag but not whether it returns ids, so the first live run has to probe it. When an endpoint returns only text, as the OpenAI API itself does, the node either re-tokenizes with M\*'s tokenizer, which can split differently at chunk boundaries, or runs in `openai_chat` mode at a graph boundary, where the endpoint owns the template and the output is text for the client.

## Cancellation, errors and usage

**Cancellation.** A client abort, a drain or a removal reaches the worker as today, and `Engine.remove_request` calls every resource's `remove_request`. The external resource cancels the stream there. That shuts the HTTP connection, which is the only cancel an OpenAI-compatible server understands, also while the endpoint is still silent before its first token. Anything that lands afterwards is dropped. Whether a vendor bills tokens it generated after the disconnect is not documented by any of the three.

**Errors.** Two cases, split by whether output has gone downstream:

- Before the first token, a 429, a 5xx or a dropped connection is retried, honouring `Retry-After`, up to `retries` times. While it waits the row is just not ready. A 4xx other than 408, 409 and 429 fails at once.
- After the first token nothing is retried. The stream can't be resumed, and its prefix has already reached the client. An error event in the stream, a stream that ends without a finish reason, or a timeout between events (`read_timeout_s`) fails the request.

A failure reaches the client through the existing path. `admit_retrieve` returns a terminal outcome, and `Admission.check_ready` fails the request with the resource's message, which the worker sends to the conductor as `FAIL_REQUESTS`. A failure wins over tokens that landed before it and are still waiting to be emitted: emitting them would end the loop on the last one as if the endpoint had finished, and the client would get a short answer with no error. The node's state lives on the endpoint, where M\* can neither copy nor recompute it. So M\* can rebuild the request from its token ids only before the first output, and the node declares no rebuild policy.

**Usage.** The prompt tokens are M\*'s own count, since M\* tokenized the prompt, and the completion tokens are the tokens the node emitted. The client sees the same usage it would from a local node. The endpoint's own usage (`stream_options.include_usage`) is kept as a per-request metric. Its cached prompt tokens (`prompt_tokens_details.cached_tokens`) are the endpoint's prefix-cache hits, which no local resource sees. A completion count that disagrees with M\*'s means the tokenizers drifted, and is logged.

**Settings.** `max_tokens` is the request's `max_output_tokens`, the seed is its M\* seed, and temperature and top-p map onto request fields (`sampling_settings`). top_k, min_p, repetition_penalty, min_tokens and ignore_eos go under vLLM's names when a request turns one on; an endpoint that doesn't take one refuses the request, which then fails with its message. A setting no endpoint takes (log-probs, a repetition window, the sampler's own details) fails the request when it reaches the worker (`refused_settings`, from the submodule's `on_request_added`), never dropped. The chat route already refuses `n > 1`. A per-vendor table follows from the vendors' compatibility pages: Groq, for one, rejects `logprobs` and `logit_bias` ([compatibility](https://console.groq.com/docs/openai)).

## What the node refuses at startup

- A node that consumes or produces hidden states. These APIs take text, token ids and images, so a node fed embeddings by another node (an omni model's talker, an ASR model's LLM fed encoder states, a VLM's LLM fed its vision tower's output) can't move out. `external_walks` refuses a walk that feeds the node another node's tensors or sends its output to another node, so the worker fails to start. A VLM served from a text-only snapshot (config.json without `vision_config`) has no vision walk, and serves.
- A node group with parallel axes or more than one rank, and a rank shared with a local node group. The endpoint does its own sharding, and a worker waiting on a remote stream has no device for a local node's forward (`config.py`).
- An API key written into the YAML (`config.py`).

## Data leaving the deployment

An external node sends its prompts to a third party. That is decided per node in the deployment config and nowhere else. No default, environment variable or fallback turns it on, and the key is read from the environment when a request is built.

## What is left

Built: `config.py` (the block and its refusals), `openai_stream.py` (one streaming request, its chunks, usage and failures), `streams.py` (per-request streams, polling, cancel, retry before the first output, the in-flight budget, a callback when output lands), `resource.py` (`ExternalStream`, the table above), `submodule.py` (`ExternalSubmodule`, the node's walks, its settings and stop check) and `serving.py` (what the worker builds in place of the model's node). Outside the package: `EngineManager.build` calls `external_serving`; the engine skips the model's declared state, rebuild policies and checkpoint for a node that keeps its state elsewhere (`NodeSubmodule.holds_model_state`); the worker turns off async scheduling for the node and binds the streams' wake-up.

Tests: `test/modular/test_external_config.py`, `test_external_streams.py`, `test_external_resource.py` and `test_external_submodule.py` drive the client, the resource through the real `StepRunner` and the submodule against a fake endpoint on loopback. `test_external_node_e2e.py` serves Qwen3.5 text-only from a snapshot of Qwen3.5-0.8B's tokenizer, chat template and config.json, with the LLM node on the fake endpoint, through the API server, data worker, conductor and worker on CPU, on both frontends: a streamed reply with M\*'s usage and the ids and settings the endpoint got, a reply cut at `max_tokens` (finish reason `length`), a non-streamed reply, rounds of 8 concurrent requests (each client gets its own reply, and the endpoint gets each prompt once), an endpoint error mid-stream reaching the client in-band, and a client abort reaching the endpoint as a closed connection. It needs Linux (the worker's `EventWakeup` is an `os.eventfd`), the `mstar_rust` extension and the tokenizer in the Hugging Face cache, and skips without them. The concurrent case is what found that a CPU worker's reads aliased the data worker's arena slots (`ArenaShmCommunicationManager` compared a `torch.device` with the string `"cpu"`), so a prompt step could read another request's prompt; that is fixed on this branch.

Still to build, in order:

1. **The prompt step, reviewed.** The refused first admit is the route built (see "The prompt step"), with a prompt step that emits nothing and the "admitted, not ready" answer as the alternatives.
2. **A GPU-less rank.** `deployment_workers` gives every rank the accelerator's device type (`mstar/conductor/workers.py`). Letting `rank_devices` say `cpu` for a rank means a worker on a GPU host can claim no GPU. A CPU-only deployment doesn't need it.
3. **A live A/B** of the same model served locally and from an endpoint, with token-level agreement at temperature 0 from logprobs, TTFT and tokens per second from `benchmark.runner`. The first thing to learn is whether the endpoint returns token ids at all; one that returns text alone fails each request with a message that says so.
4. **Refusals before the workers start.** The hidden-state refusal runs on the external node's worker, so a bad config fails the deployment at worker start. The conductor's `validate_deployment` could report it with the other placement problems. A VLM could also serve its text walks from an endpoint and refuse media requests at intake, rather than needing a text-only snapshot.
5. **A reply of no tokens.** An endpoint that ends a stream without a token (one that swallows its EOS id) fails the request, since the prompt step has to emit one. Emitting the model's stop id there would let it finish cleanly.

Later: rate limits as admission (requests and tokens per minute beside `max_in_flight`), a span of a row's landed tokens per step if the per-token step overhead caps the node, a local and an external replica of one node with overflow routing in `mstar/conductor/routing.py`, and adapters for endpoints that serve speech models.
