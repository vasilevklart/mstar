# Packaging and releases

## Install names

The engine is published as **`mstar-ai`** on PyPI. The bare `mstar` name is
taken by an unrelated project, and PyPI's similarity rule (separators are
dropped before names are compared) refuses `m-star` while that project
exists. The import package and console scripts are unchanged:

```
pip install mstar-ai
python -c "import mstar"
mstar --help
```

`mstar-project` and `mstar-serve` are alias packages (under
`packaging/aliases/`) that carry no code and just depend on `mstar-ai` of
their own version (from the alias release after 0.3.0; 0.3.0's and earlier
require any `mstar-ai`), so `pip install mstar-project` resolves to the same thing
and `pip install -U mstar-project` upgrades the engine too (with the extras a
user installed, `pip install -U "mstar-project[all]"`, or a new release's new
optional dependencies are left out; with both aliases installed, upgrade both
in one command, or the one left behind holds the engine back). They mirror mstar-ai's
extras, so `pip install "mstar-project[all]"` forwards to `mstar-ai[all]`. Keep
their `[project.optional-dependencies]` in sync when mstar-ai's extras change.
PyPI treats `mstar-ai`, `mstar_ai`, `mstar.ai` and `MSTAR-AI` as one name.

## Default configs

`configs/` stays the single source of truth at the repo root (unchanged for
checkouts). At build time `setup.py` copies `configs/*.yaml` into the
`mstar/default_configs/` package, so the wheel ships them under the `mstar`
namespace (not as a top-level `configs` package, which would clash with any
other distribution shipping one). `MANIFEST.in` grafts `configs/` into the
sdist so a wheel built from the sdist copies them too. Nothing is duplicated
in git. The CLI resolves via `importlib.resources.files("mstar.default_configs")`
for a pip install and falls back to the repo `configs/` for checkouts.

## Rust extension and frontend in the Linux wheels

Besides the sdist and a pure-Python `py3-none-any` wheel, each release builds
a manylinux wheel per CPython version (3.12, 3.13, 3.14) and architecture
(x86_64, aarch64) with cibuildwheel. Those wheels also carry the `mstar_rust`
extension (`rust/`) and the `mstar-server` HTTP frontend binary
(`rust/server/`, installed into the environment's `bin/`). `setup.py` compiles
both with setuptools-rust only when `CIBUILDWHEEL=1`; every other build,
including `pip install -e .`, is pure Python, and a checkout builds the Rust
parts with maturin and cargo (docs/installation.rst). pip picks the matching
manylinux wheel and falls back to the pure one elsewhere, which can import
mstar but cannot serve until the extension and `mstar-server` are built
(docs/installation.rst).

- **Compiler.** `rust-toolchain.toml` at the repo root pins the Rust version
  for CI, the release wheels and local builds. Bump it there.
- **Third-party licenses.** Before building, the workflow runs
  [cargo-about](https://github.com/EmbarkStudios/cargo-about) with
  `rust/about.toml` over `rust/` and over `rust/server` and writes
  `LICENSES-THIRD-PARTY-mstar_rust.txt` and
  `LICENSES-THIRD-PARTY-mstar-server.txt`, which ship in each Rust wheel's
  `dist-info/licenses/`. A crate under a license not in `accepted`
  fails the `wheels` job. The C/C++ that crates vendor is declared there by
  hand (libzmq via zeromq-src, Oniguruma via onig_sys, esaxx via esaxx-rs);
  check those entries when bumping those crates.
- **libzmq.** libzmq 4.3.4, statically linked into both binaries, is
  LGPL-3.0-or-later with its own static-linking exception (the end of its
  `COPYING.LESSER`, which the notices carry in full). Its source is the
  unmodified upstream release that the zeromq-src 0.2.6+4.3.4 crate vendors:
  <https://github.com/zeromq/libzmq/releases/tag/v4.3.4>. The build only adds
  defines (`.cargo/config.toml`).
- **Two copies of `mstar_rust`.** `maturin develop` (or `pip install ./rust`)
  installs `rust/` as a separate `mstar-rust` distribution, a `mstar_rust/`
  package directory. In an environment that also has a Rust wheel's top-level
  `mstar_rust.*.so`, the package directory wins (Python's path finder takes a
  package directory over a same-named module), so the maturin build is what
  loads; the startup line `control mesh transport: rust <version> from
  <path>` names it. The two own different files, so uninstalling one never
  deletes the other's: `pip uninstall mstar-rust` goes back to the wheel's
  copy.
- **Checks.** Each wheel is installed without dependencies into a clean venv
  outside the build container and must import `mstar_rust` at the version
  `EXPECTED_MSTAR_RUST_VERSION` names, list both license notices, and have an
  `mstar-server` that links no libpython and runs `--help` without
  `LD_LIBRARY_PATH`. Then each is installed with its dependencies (CPU torch)
  and runs `test/rust` from a copy of `test/`, so `mstar` imports from the
  wheel. A failure in either keeps the Rust wheels off PyPI.

## Cutting a release

Version lives in `pyproject.toml` (`[project] version`), and the alias
packages carry the same version in `packaging/aliases/*/pyproject.toml`. To
release:

1. Bump the version in all three pyproject files, and the aliases' `mstar-ai==` pin with it
   (test/ci/test_alias_packages.py checks both), and land it on `main`.
2. From a clean checkout of that commit, record `candidate_sha=$(git rev-parse HEAD)`
   and run the preflight below. Every step must pass.
3. Publish the reviewed notes with `gh release create "v${V}" --target "$candidate_sha"
   --notes-file "$notes_file"`, where `notes_file` is the release notes file.
   This tags the tested commit even if `main` has advanced.
4. The `Publish to PyPI` workflow builds the engine and the alias packages
   and uploads them over Trusted Publishing (OIDC, no token stored in the
   repo), in one `pypi` job that one reviewer of the `pypi` environment
   approves: the Linux Rust wheels above first, then the sdist and the pure
   wheel, then the aliases.

### Preflight

Run these checks on `candidate_sha` with `V` set to the new version and `P`
to the previous one.

1. **The tag is new.** `git ls-remote --exit-code origin "refs/tags/v${V}"`
   exits 2 (no such ref). A tag is never moved or reused, even after a failed
   release run.
2. **Run `python3 -m unittest discover -s test/ci`.** The source checks compare
   documented config paths, default model names and extras with the checkout,
   and the release and manual wheel selectors with the Python classifiers.
3. **The candidate packages build, from that commit.** `gh workflow run
   release.yml --ref <branch>`, with the branch at the commit to tag, builds
   and tests every CPython on x86_64 and aarch64 and publishes nothing. Check
   that the successful run's `headSha` (`gh run view <run> --json headSha --jq .headSha`)
   equals `$candidate_sha`, then download each wheel artifact into an empty `dist/` with its
   own `gh run download <run> -n <artifact> -D dist` (several `-n` in one call
   put each in a subfolder). Build the sdist, the pure wheel and the aliases
   into the same `dist/` as in *Local build* below.
4. **Check installs and upgrades on a CPU-only Linux box.** Set `dist` to the
   absolute path of the candidate `dist/` and work outside the checkout.
   - In a fresh venv on each listed Python, install `"mstar-ai==$V"` with
     `--find-links "$dist"`. Check for a manylinux `Tag:` in its `WHEEL` file.
   - Set `alias=mstar-project`, then repeat with `alias=mstar-serve` in a
     separate fresh venv. Install both packages at `P` from PyPI only. This
     first install ignores configured indexes and find-links directories.

     ```sh
     PIP_CONFIG_FILE=/dev/null python -m pip --isolated install --index-url https://pypi.org/simple \
       "$alias==$P" "mstar-ai==$P"
     check_pair() {
       python - "$alias" "$1" <<'PY'
     import sys
     from importlib.metadata import version

     alias, expected = sys.argv[1:]
     actual = (version(alias), version("mstar-ai"))
     assert actual == (expected, expected), (alias, actual, expected)
     PY
     }
     check_pair "$P"
     ```

     After that assertion passes, run the notes' alias upgrade command with
     only `--find-links "$dist"` added. Run `check_pair "$V"` and `python -m pip check`.
   - Separately install `"mstar-ai[all]==$P"` from PyPI in a fresh venv and
     verify `version("mstar-ai") == P`. Run the notes' upgrade command with
     `--find-links "$dist"`, assert `version("mstar-ai") == V` and run `python -m pip check`.
   - Check that every documented `--config configs/<name>.yaml` resolves from
     an empty directory (a server needs a GPU to go further).
5. **Run the README examples on a GPU with cold caches.** Install `V` from
   `dist/` in a fresh venv using the README's extras, plus `openai` for its
   OpenAI-client example. Copy the SDK examples into a temporary directory
   outside the checkout and run them there; save the image the `generate_image`
   example returns as `cat.png`, which the next example reads. Check the
   installed version and that `mstar.__file__` points into the venv. Wait for
   `mstar serve bagel`'s `/health` to return 200, and run each example against
   the model it names, including Orpheus for speech.
6. **The notes cover every breaking change since `P`:** every PR labeled
   `breaking`, and every `MSTAR_*` variable that `P` read and `V` doesn't, are
   in the notes or `docs/upgrading.rst`. The notes' install line installs a
   runtime (`[all]` or a model's extra), not bare `mstar-ai`.
7. **Known blockers are resolved, not noted.** A derisk or review that says a
   step will fail goes to the release owner before the tag, and the release
   waits for it.

One-time PyPI setup: each project needs a pending Trusted Publisher (owner
`mstar-project`, repo `mstar`, workflow `release.yml`, environment `pypi`).
PyPI allows only one pending publisher per configuration at a time and turns
it into a real one at the first upload, so the three projects are bootstrapped
in turn: add the publisher for `mstar-ai` and publish the release (the alias
steps fail as not authorized), add the one for `mstar-project` and re-run the
failed job, then the same for `mstar-serve`. The uploads skip files that
already exist, so re-runs are safe. Once all three projects exist, a single run
publishes all of them.

## Local build / dry run

```
pip install build twine
python -m build                                        # -> dist/mstar_ai-<ver>.tar.gz + .whl
python -m build --outdir dist packaging/aliases/mstar-project
python -m build --outdir dist packaging/aliases/mstar-serve
twine check dist/*
twine upload --repository testpypi dist/*              # optional TestPyPI dry run
```

The alias packages are published by the release workflow together with the
engine, so they need no separate upload.

`python -m build` makes only the pure-Python wheel. The Linux Rust wheels need
cibuildwheel (Docker) with the workflow's `CIBW_*` settings. The workflow
builds and checks them without publishing: for CPython 3.12 on any pull
request that touches `rust/`, the build files or the workflow, and for every
listed CPython from the Actions tab on any branch (`Run workflow`). Only a
published Release runs the publishing job.
