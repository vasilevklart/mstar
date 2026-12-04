# Mintlify documentation

This directory contains the M* Mintlify site. The existing
Sphinx source and publishing workflow remain active during migration.

## Preview and validate

Install Node.js 22 LTS, then run from this directory:

```bash
npx --yes mint@4.2.1184 dev
```

The preview opens at `http://localhost:3000`. Before submitting changes, run:

```bash
npx --yes mint@4.2.1184 validate
npx --yes mint@4.2.1184 broken-links
```

The pinned CLI is a documentation tool only; it is not a Python runtime dependency.

## Publishing

Mintlify's GitHub App publishes this directory to https://docs.m-star.org from the
configured branch. The Sphinx workflow publishes the existing site independently.

## Migration status

- Installation, quickstart, architecture, serving, clients, models, speech
  recognition, metrics, environment variables, evaluation, and model authoring
  are converted from the corresponding `.rst` guides. The introduction and
  `reference.mdx` provide the landing page and guide navigation.
- The generated Python API reference continues to use Sphinx. Migrating narrative
  pages does not replace the docstring generation pipeline. `api.mdx` links to
  that reference; Python symbol links in the guides open their source on GitHub.
- Both copies are maintained manually during migration. There is no automatic
  RST-to-MDX synchronization.

The `.rst` files remain the canonical sources during this transition. Update a
guide's `.rst` and `.mdx` files in the same PR when changing overlapping content;
this rule also appears in the [root contributor guide](../../CONTRIBUTING.md#documentation)
and [AGENTS.md invariant 9](../../AGENTS.md#9-update-the-documentation). Check code blocks,
tables, callouts, internal links, and section anchors in the local preview.

When editing a reference, compare CLI flags and defaults with the parsers in
`mstar/cli/main.py` and `mstar/api_server/entrypoint.py`. Check environment
variables at their read sites and HTTP routes in `rust/server/src/main.rs`.
For catalog edits, check launch keys against `DEFAULT_CONFIGS`, placement against
the shipped YAML, extras against `pyproject.toml`, and maturity against the
README. Follow links to renamed sections in the preview.

Converted headings have explicit IDs, such as `## Metrics {#serving-metrics}`.
Keep an ID stable when editing a heading so incoming section links continue to
work. For links within Mintlify, use `/page` or `/page#section-id`.

## Which page a change goes on

The site follows [Diátaxis](https://diataxis.fr/): every page is one of four
modes, and a page stays in its mode. This applies to agents and humans alike.

| The change is | Mode | Where it goes |
| --- | --- | --- |
| A flag, config key, environment variable, route, default, limit or model key | Reference | `reference/*`, `environment_variables.mdx`, the catalog row in `models.mdx`, `api.mdx` |
| Steps to get one task done: install, serve, call a route, tune, upgrade, port a model | How-to | `installation.mdx`, the guides under "Run a deployment", the model's recipe page in `models/`, and the model-author guides (`adding_models.mdx`, `contributing/*`) |
| Why something works the way it does: design, trade-offs, internals | Explanation | `architecture.mdx`, or a design note in `docs/design/` |
| The first run, start to finish, for a newcomer | Tutorial | `quickstart.mdx` only: one path that works, no options |

- **State a fact once, on its reference page,** and link to it from a how-to
  rather than restating it. A copied default goes stale on one page first.
- **Split a change that mixes modes.** A how-to that grows a table of every
  option moves the table to reference; an explanation of why moves to the
  explanation page and leaves a one-line link.
- **A new model** gets a catalog row in `models.mdx` (reference), a recipe page
  `models/<name>.mdx` (how-to) and a nav entry in `docs.json`;
  `test/ci/test_model_recipes.py` checks all three.
- **Keep an edit minimal and factual** when correcting drifted text: change the
  wrong sentence, don't restructure the page around it.

