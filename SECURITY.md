# Security Policy

## Reporting a vulnerability

Please do not report security vulnerabilities in public issues, discussions, pull requests or Discord.

Submit your report through the
[private vulnerability reporting form](https://github.com/mstar-project/mstar/security/advisories/new)
(the repository's **Security** tab → **Report a vulnerability**). The report is private to you and the
people with access to the advisory. If the form is unavailable, open a public issue asking for a private
security contact, and leave out every detail of the vulnerability.

Include as much of this as you can:

- the installed `mstar-ai` version (`mstar --version`, or `python -m pip show mstar-ai` in the serving
  environment), or the Git commit for a source checkout, and how you installed it;
- the component: the API server, the `mstar-server` HTTP frontend, the Python SDK, a model loader, or the
  tensor transport;
- steps to reproduce, and the impact you expect (for example remote code execution, reading files outside an
  upload, or denial of service);
- whether the issue is already public anywhere.

We will acknowledge the report, work with you on a fix, and credit you in the advisory unless you prefer
otherwise.

## Supported versions

We support the latest `mstar-ai` release on PyPI. Security fixes land on `main` and ship in the next
release; users of affected versions should upgrade to the release that contains the fix.

## Scope

This policy covers the code in this repository: the `mstar-ai` Python package, `mstar_rust` and
`mstar-server`. Report vulnerabilities in dependencies (for example PyTorch, FlashInfer or Mooncake) to
their projects; tell us as well if M\* is affected in a way we should mitigate.

## Running M\* safely

- **Network exposure.** By default `mstar serve` listens on all IPv4 interfaces on port 8000, and any client
  that can reach it can submit inference requests. For local use, bind to `127.0.0.1` with `--host`. If you
  set `MSTAR_SERVER_HOST`, the Rust frontend uses that address.
- **Authentication.** For access from outside a trusted network, set a nonempty `MSTAR_API_KEY` or pass
  `--api-key`, terminate TLS at a reverse proxy, and restrict direct access to the backend. `/health`,
  `/metrics` (when enabled) and OpenPI's `/healthz` accept requests without the key, so limit them to your
  probes and monitoring.
- **Internal transports.** The API key applies only to HTTP and WebSocket requests. Keep the default
  shared-memory tensor transport on a single node unless you need a network transport. With TCP or RDMA,
  restrict the tensor transport, control and distributed rendezvous ports to trusted cluster peers.
- **Model sources.** Deploy only checkpoints, tokenizers and model code from sources you trust, pinned to
  reviewed revisions. A loader that sets `trust_remote_code=True` can run Python from the model repository
  with the permissions of the account running it.
- **Uploads and remote media.** Treat uploaded media as untrusted and possibly sensitive. Use a dedicated
  `--upload-dir` that only the service account can read, limit its disk usage, and remove files left after an
  unclean shutdown. Keep remote media fetching off unless you need it; if you set `MSTAR_ALLOW_REMOTE=1`,
  restrict destinations with `MSTAR_REMOTE_ALLOWED_HOSTS`.
