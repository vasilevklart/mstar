Architecture
============

High-level components
---------------------

``mstar`` is organized as a set of cooperating processes:

- **API server** (``mstar/api_server/``): accepts ``POST /generate`` and the OpenAI
  routes, tokenizes/loads media, dispatches the request, and streams results back to the
  client. Entry point: ``mstar.api_server.entrypoint:main`` (the ``mstar-serve`` console
  script). HTTP is served by ``mstar-server`` (``rust/server/``), which talks to the
  Python process over a local bridge; ``--python-frontend`` serves it from the
  deprecated FastAPI app instead.
- **Conductor** (``mstar/conductor/``): central coordinator. It manages the request
  lifecycle, handles graph-walk transitions, selects workers, routes inputs, and
  detects completion.
- **Workers** (``mstar/worker/``): one process per GPU. Each runs an engine manager and a
  micro-scheduler (continuous batching), drives eviction and offload, and routes tensors
  directly to downstream workers.
- **Engine** (``mstar/engine/engine.py``): the single execution backend that runs
  submodules on the GPU. It compiles forwards, captures CUDA graphs, batches requests, and
  runs each step's resource lifecycle: admit, plan, forward, commit.
- **Resources** (``mstar/engine/resources/``): the state that a node's compute uses. This
  includes paged KV caches, the attention planned over them (FlashInfer, AITER or dense),
  cross-attention over a fixed context, cacheless (ragged) attention for encoder towers
  that attend within one packed forward, recurrent state pools and the linear attention
  planned over them (gated DeltaNet, for hybrid models whose non-KV layers carry a
  fixed-size state instead of a growing cache), position embeddings, and samplers. A model
  declares which resources each node needs, and the engine builds them. A node that
  declares no resources receives none. VAE encoders, codec decoders, and projection and
  combine stages are examples.
- **Models** (``mstar/model/``): each model declares its computation graph, tokenization,
  node resources, and submodules. Registered via ``mstar/model/registry.py``.
- **Graph** (``mstar/graph/``): computation-graph primitives — ``GraphNode``,
  ``Sequential``, ``Parallel``, ``Loop``, ``GraphEdge``.
- **Communication** (``mstar/communication/``): ZMQ-based IPC/TCP messaging; tensor
  transport over RDMA or TCP.
- **Streaming** (``mstar/streaming/``): streaming output with configurable chunking
  policies and async partition topology.

Process failures
----------------

A worker that dies (an exception during setup, an OOM kill, a segfault) sends nothing, so
the conductor polls its worker process handles during the startup wait and, twice a
second, from its main loop. A dead worker is fatal for the deployment. The conductor logs
the worker, its pid, its exit code or signal and the nodes it hosted, fails every request
that is still waiting with a 503 that names it, terminates the remaining workers and exits
non-zero. The API server polls the conductor the same way. If it exits before the workers
are ready, the server never binds. If it exits while serving, pending requests get a 503,
new ones are refused, the HTTP server stops and the process exits non-zero. Each worker
also watches its parent and exits if the conductor is gone, so a conductor that is killed
outright cannot leave workers behind holding GPU memory. The conductor watches the API
server the same way, so an API server that is killed outright takes the whole deployment
down with it. SIGINT and SIGTERM shutdowns are unaffected.

Core design principles
----------------------

- **Models define execution plans.** Each model provides its own graph walks (e.g.
  ``prefill``, ``decode``, ``image_gen``) via ``get_graph_walk_graphs()``.
- **Disaggregated.** Logical computation nodes map to physical workers via the YAML
  config's ``node_groups`` (node names → GPU ranks).
- **Models declare, the engine executes.** A model declares its state in
  ``declare_state()`` and any other resources in ``get_node_resources()``, and declares what each step does to them in
  ``NodeSubmodule.declare_step()``. The engine performs admission, planning, capture and
  commit. A step that cannot be admitted therefore becomes backpressure that the scheduler
  can resolve by eviction, instead of an error inside a forward pass.
- **Graph-driven scheduling.** The conductor schedules graph walks and their transitions
  to coordinate multi-engine pipelines, including async producer/consumer partitions.

Execution flow (simplified)
---------------------------

1. The API server receives a request, loads media, and calls the model's
   ``process_prompt`` to produce the initial tensors.
2. The conductor asks the model once, at ingest, for each partition's walk plan
   (``walk_plan``: e.g. ``prefill`` then ``decode``), and runs it: it sends each walk its
   inputs and moves to the next walk as each one completes.
3. Workers execute the ready graph nodes on GPU through the engine. The engine declares
   and admits each step's resource work around the forward pass. Workers then route the
   output tensors to downstream nodes and workers.
4. Outputs marked for the client are post-processed (``postprocess``) and streamed back.

Hardware platforms
------------------

M* serves on NVIDIA GPUs through CUDA. AMD Instinct MI300X and MI325X (``gfx942``) are an
AMD preview for the models listed in :ref:`models:Running on AMD GPUs`, installed as
:ref:`installation:AMD GPUs (ROCm)` shows. Intel GPUs serve BAGEL only. Model code and
configs are the same on every platform; the engine's resources pick their kernels when
they are built.

This prints the platform M* resolved and the GPU's architecture: ``CudaPlatform() sm_90``
on an H100 or H200, ``RocmPlatform() gfx942`` on an MI300X or MI325X (where ``rocm-smi``
replaces ``nvidia-smi``), and ``XpuPlatform() None`` or ``CpuPlatform() None`` elsewhere:

.. code-block:: bash

   python -c "from mstar.platforms import current_platform; print(current_platform, current_platform.arch())"

Kernels on AMD GPUs
~~~~~~~~~~~~~~~~~~~

A resource whose ``backend`` is ``auto``, the default, runs these:

.. list-table::
   :header-rows: 1
   :widths: 26 30 44

   * - Resource
     - NVIDIA
     - AMD (ROCm)
   * - Paged attention
     - FlashInfer
     - AITER's unified attention. Sliding-window pools, and non-causal steps with more
       than one query per row (DiT denoise), run on AMD's FlashInfer build (``fa2``).
   * - Cross-attention
     - FlashInfer
     - AITER's unified attention
   * - Ragged attention (encoder towers, DiT self-attention)
     - FlashInfer, or the kernel the ``ragged_attention`` table picks
     - AITER's ``flash_attn_varlen_func``, or AMD's FlashInfer without AITER
   * - Dense attention (``backend: dense``)
     - FlashAttention-3 (``fa3-fwd``)
     - AITER's ``flash_attn_varlen_func``
   * - Gated DeltaNet (Qwen3.5)
     - FlashInfer
     - AITER, with FlyDSL for decode
   * - RMSNorm, fused add and RMSNorm, RoPE, sampling
     - FlashInfer
     - AMD's FlashInfer build
   * - TP all-reduce, add and RMSNorm
     - FlashInfer's fused all-reduce
     - Not run on AMD GPUs yet
   * - MoE routed experts
     - M*'s Triton kernels and tuned tables
     - The same Triton kernels, with tables for MI300X and MI325X

A backend named in the config is used as named, and one that cannot run on the platform
stops the server at startup. When neither AITER nor AMD's FlashInfer imports, the worker
stops at startup and names what to install.

The MoE tables are read by GPU model, as on NVIDIA. A virtual function ("AMD Instinct
MI300X VF") reads its GPU's table. DigitalOcean's MI325X virtual function shows up in
torch as "AMD Radeon Graphics", because the ``amdgpu.ids`` file that ROCm 7.2 and torch's
wheels ship does not list its PCI id; M* finds its table by that PCI id.

On ROCm, captured buckets of up to 32 tokens autotune their GEMMs over ATen (hipBLASLt)
only. That matters where a capture compiles under max-autotune: at ``-O2``, and at every
level for the models whose captures pin it, such as Orpheus.

Paged attention needs AMD's FlashInfer build at a power-of-two page size of 64 or less,
where AITER's kernel reads past a row's last token without masking it. The default page
size is 128. ``auto`` also takes AMD's FlashInfer build for an attention with a sliding
window (declared, or kept by its cache), an ``sm_scale``, a ``context_parallel`` cache or
a node whose steps split over SP ranks; without the build, these stop the server at
startup with an error naming ``amd-flashinfer``. A non-causal step with several queries
per row and block-causal ragged attention need it only once they run, so a missing build
stops them at capture warmup if their walk is captured, and otherwise at the first request
that reaches them.

Accelerator graphs capture as on NVIDIA. AITER's chunked GDN prefill cannot be captured,
so Qwen3.5's prefill buckets up to ``linear_attn.max_captured_prefill_tokens`` (512 by
default) capture a sequential kernel, and larger ones run eagerly. Set it under the
config's ``resources:`` block:

.. code-block:: yaml

   resources:
     linear_attn:
       max_captured_prefill_tokens: 256

``MSTAR_REQUIRE_ACCELERATOR_GRAPHS=1`` counts those eager buckets as failed captures.

Picking GPUs on ROCm
~~~~~~~~~~~~~~~~~~~~

HIP reads ``HIP_VISIBLE_DEVICES`` before ``CUDA_VISIBLE_DEVICES``. On ROCm,
``mstar serve --gpus 0,1`` sets both. Without ``--gpus``, ``mstar serve`` refuses to start
when the two name different GPUs.

Numerics on AMD GPUs
~~~~~~~~~~~~~~~~~~~~

- hipBLASLt can give one row a slightly different result at a different batch size, so
  outputs that match bit for bit between a batched and a single-row run on NVIDIA may not
  on ROCm. Greedy output can differ between two server processes at near-tied tokens.
- M* sets torch's fp32 matmul precision to ``high``, which on ``gfx942`` runs fp32 matmuls
  at reduced precision.
- MIOpen's split-K implicit-GEMM conv solvers are not deterministic. On ROCm the conductor
  turns them off unless you set their variables (:ref:`environment_variables:Compilation`).
