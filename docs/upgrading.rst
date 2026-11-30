Upgrading from 0.2.1
====================

0.3.0 has breaking changes. This page lists what a 0.2.1 deployment, client or out-of-tree model meets, with the
PRs that made each change.

Install
-------

Upgrade the whole environment, not only the engine:

.. code-block:: bash

   uv pip install -U --torch-backend=auto "mstar-ai[all]"

``pip install -U mstar-ai`` alone upgrades only ``mstar-ai``: it leaves an ``[all]`` environment short of 0.3.0's
new requirements, and in a new environment it installs no model runtime. If you installed through ``mstar-serve`` or
``mstar-project``, upgrade ``mstar-ai`` itself as well.

**If you installed on 2026-11-30 between 02:04 and 02:45 UTC**, you may have the pure-Python wheel, which can't
serve. An upgrade keeps it. Reinstall with:

.. code-block:: bash

   pip install --force-reinstall --no-deps mstar-ai==0.3.0
   # or: uv pip install --reinstall-package mstar-ai mstar-ai==0.3.0

Install and runtime
-------------------

- **Serving needs the compiled** ``mstar_rust`` **extension.** The Python graph runtime (#1130) and the pyzmq
  transport with ``MSTAR_RUST_ZMQ`` (#1131) are gone, and pyzmq is no longer a dependency.

  - On Linux x86_64 or aarch64 with CPython 3.12 to 3.14, mstar-ai's Linux wheel carries the extension.

  - From a checkout, build ``rust/`` with maturin (see :doc:`installation`).

  - Remove ``MSTAR_RUST_ZMQ`` from your environment.

- **The extension is version 0.2.0, and a mismatched one is refused at startup** (#1153, #1597). If you built
  ``mstar-rust`` from a checkout before, rebuild it, or ``pip uninstall mstar-rust`` so it stops shadowing the
  wheel's copy. The error prints the command.

- **mstar serve serves HTTP from** ``mstar-server`` **, not uvicorn/FastAPI** (#1413).

  - ``--rust-frontend`` is accepted but does nothing.

  - ``mstar serve`` exits with code 3 when ``mstar-server`` dies.

  - The Python frontend stays behind ``--python-frontend``, deprecated.

  - From a checkout, build ``rust/server`` with cargo or set ``MSTAR_SERVER_BIN``.

  - If you start ``mstar-server`` by hand, set ``MSTAR_OPENAI_ADAPTER``, or the chat, audio, image and video
    routes return 404 (#757).

- **Dependency floors moved** (#511, #1346):

  - torch ``>=2.10,<2.13``, torchvision ``>=0.25``, torchaudio ``>=2.10,!=2.11.1``.

  - flashinfer-python is pinned to 0.7.2 in most extras (#376, #852).

  - ``qwen3_omni`` and ``all`` need transformers ``>=5.18`` (#836).

  - Also mooncake-transfer-engine ``>=0.3.13.post1`` (#467), datasets ``>=3`` (#566), av ``>=19`` (#1215),
    starlette ``>=1.3.1``, h11 ``>=0.16``, python-multipart ``>=0.0.31``, Pillow ``>=12.3``, and setuptools
    ``>=78.1.1`` to build (#511).

  Upgrade the torch stack first. An environment that shares a different flashinfer pin (a vLLM or SGLang install,
  say) needs its own venv.

- **The CUDA Docker images use torch 2.10 on CUDA 13**, which needs an r580 or newer driver (#511). No 0.3.0 image
  is published; build one from ``docker/``.

- **qwen-tts left the** ``qwen3_tts`` **and** ``all`` **extras** (#473). For Qwen3-TTS, also run
  ``uv pip install --no-deps "qwen-tts==0.1.1"``.

- **Checkpoint loading is stricter.**

  - Qwen3-Omni, OmniVoice and the Nemotron duplex tokenizer load with ``trust_remote_code=False`` (#654).

  - The weight loader refuses a quantized checkpoint for every model except GLM-5.2 and GLM-5.3-Flash. Such
    checkpoints used to load and serve wrong output (#1357). Use the official BF16 weights.

- **Shared memory and IPC.**

  - The SHM transport always uses the arena, sized from free ``/dev/shm``, and ``MSTAR_SHM_ARENA`` is gone (#1132).
    Give containers a larger ``--shm-size``.

  - Segments live under a per-launch ``MSTAR_DEPLOYMENT_TOKEN``, which separately started processes must share
    (#552, #862).

  - The default socket prefix is now ``/tmp/mstar_<user>_<port>/`` (#619). Pass ``--socket-path-prefix`` if your
    tooling expects a fixed path.

Requests and responses
----------------------

- **Media can no longer name server file paths, and remote http(s) URLs, which 0.2.1 fetched in chat messages, are
  refused** (#411, #645). Send media as ``data:`` URLs or uploads.

  - A server started with ``MSTAR_ALLOW_REMOTE=1`` fetches them again, but still refuses private and metadata
    addresses.

  - ``MSTAR_REMOTE_ALLOWED_HOSTS`` limits fetches to the hosts it lists.

- **Size limits are on by default** (#510, #609, #611, #641, #647).

  - Bodies over 128 MiB get a 413; transcription uploads may be up to 512 MiB.

  - Images ``n`` is 1 to 10, and pixel, media-count and audio-length caps apply.

  - BMP and TIFF are refused except by FLUX.2 klein, LingBot-World and MiniMax-H3.

  - Raise the ``MSTAR_MAX_*`` variables (:doc:`environment_variables`) if your traffic needs more.

- **Validation is stricter on every endpoint** (#399, #402, #403, #404, #413, #414).

  - Out-of-range or mistyped knobs get a 400 naming the knob, instead of being ignored or clamped.

  - ``repetition_penalty``, ``min_p`` or another penalty on a model that doesn't enable it is a 400.

  - Schema failures are 400, not 422.

  - A refused stream returns its real status, not a 200.

- **Fields 0.2.1 dropped silently are now a 400** (#1178).

  - On chat: ``n>1``, ``stop``, ``logprobs``, ``logit_bias``, presence and frequency penalties, ``stop_token_ids``,
    ``best_of>1`` and non-text ``response_format``.

  - On images and videos: ``response_format: "url"``, and ``n>1`` on edits and videos.

  - Off values (``n: 1``, ``stop: null``, ``tools: []``) still pass.

  - A field M* doesn't know at all is still ignored and logged on the server.

- **Chat completions** refuse unknown roles and requests for tool calls; 0.2.1 ignored the tools. Replies no longer
  end with their stop token (#340).

- **Output length is exact and checked** (#403, #604, #794, #808, #869).

  - ``max_tokens``, ``max_completion_tokens`` and ``max_new_tokens`` fold into ``max_output_tokens``.

  - A request that can't fit the context gets a 400 instead of being cut.

  - ``max_output_tokens=N`` now gives N tokens, where most models gave N+1.

- ``request_id`` is at most 128 characters from ``[A-Za-z0-9._:-]``, and reusing an in-flight one is a 409
  (#519, #618).

- ``/generate`` **takes forms only**; a JSON body is a 400 (#1171).

- **Server faults reach clients as a generic message with an error id**, not raw exception text (#646).
  Undecodable uploads are a 400 on every loader (#395).

- **Streamed** ``/v1/audio/speech`` **with** ``response_format="pcm"`` sends bare PCM16 as ``audio/pcm``, without
  the WAV header (#276).

- **Transcription.** Whisper and Qwen3-ASR cut long uploads into 30 s windows transcribed in parallel (#568, #890,
  #1248).

  - Send ``long_form="sequential"`` (Whisper) or ``window_seconds=1200`` (Qwen3-ASR) for the old behavior.

  - Models without timestamps return one segment per window.

Outputs that change on purpose
------------------------------

Re-baseline golden outputs:

- Unset knobs take the checkpoint's ``generation_config.json``; BAGEL and Orpheus keep their recipes. Each sampler
  derives its own seed from the request seed, and BAGEL prompts render per role (#340, #402, #404, #413, #414).

- The prefix cache is on by default for BAGEL and Orpheus. Send ``prefix_cache: false`` when output must be
  bit-reproducible (#280, #401).

- ``pi05_droid`` serves the real ``lerobot/pi05_droid`` fine-tune, and expects the raw 8-value joint state and two
  cameras. Base pi0.5 inputs now match openpi (#800, #804, #1316).

- Cosmos3 image-to-video center-crops the conditioning image; set ``conditioning_resize: stretch`` for the old
  behavior (#878).

- Qwen3-Omni starts streamed audio after 12 frames instead of 25 (#443).

- Wan 2.2 compiles only the sizes in ``compile_dit_sizes`` (#627).

- Async scheduling is on by default for TP/SP nodes; ``MSTAR_TP_ASYNC_SCHED=0`` turns it off (#938, #1075).

- A top-level ``autocast_dtype`` can no longer turn autocast on for a model that runs without it; startup refuses
  it (#810).

Config, environment and logging
-------------------------------

- **CUDA graph settings are now accelerator settings** (#262). ``cuda_graph:`` is ``accelerator_graph:``, and these
  were renamed:

  ==========================================  ==============================================================
  0.2.1                                       0.3.0
  ==========================================  ==============================================================
  ``MSTAR_VIT_CUDA_GRAPH``                    ``MSTAR_VIT_ACCELERATOR_GRAPH``
  ``MSTAR_VIT_CG_BATCH_SIZES``                ``MSTAR_VIT_ACCELERATOR_GRAPH_BATCH_SIZES``
  ``COSMOS3_DISABLE_CUDA_GRAPH``              ``COSMOS3_DISABLE_ACCELERATOR_GRAPH``
  ``COSMOS3_DISABLE_PREFILL_CUDA_GRAPH``      ``COSMOS3_DISABLE_PREFILL_ACCELERATOR_GRAPH``
  ``mstar.engine.cuda_graph_config``          ``mstar.engine.accelerator_graph_config``
  ``mstar.engine.cuda_graph_runner``          ``mstar.engine.accelerator_graph_runner``
  ==========================================  ==============================================================

  ``COSMOS3_VAE_DECODE_FP32`` and ``WAN22_VAE_DECODE_FP32`` are gone.

- **Prefill capture ladders are one top-level** ``prefill_token_buckets`` **key** (#1184).
  ``model_kwargs.prefill_token_buckets`` fails to load with a pointer to it, ``COSMOS3_PREFILL_CAPTURE_TOKENS`` only
  warns, and ``MSTAR_VIT_CG_TOKEN_BUCKETS`` is ignored.

- Lockstep instances must list their ranks in ascending order (#948, #949).

- Per-request log lines moved to DEBUG, with a once-a-minute INFO summary; ``MSTAR_LOG_REQUESTS=1`` brings them back
  (#1489).

Out-of-tree model code
----------------------

Models declare their state on the State Contract (``mstar.engine.state``) and use ``walk_plan`` (#1134, #1227,
#1232, #1244, #1494). Port custom packages with :doc:`adding_models` and start them once. In detail:

- Per-request state is keyed by ``fwd_info.rid_handle`` (#320), and ``KVConfig`` is abstract (#251).

- ``model_kwargs`` must be plain data, since pickle left the wire (#326, #407).

- Graph declarations that served wrong now fail at startup (#553, #614).

- ``enable_repetion_penalty`` is now ``enable_repetition_penalty`` (#414).

- ``capture_batch_sizes=[]`` captures nothing (#1373).
