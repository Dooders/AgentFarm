# Documentation style guide

Conventions for AgentFarm docs under `docs/`.

## Layout

| Tier | Directory | Purpose |
|------|-----------|---------|
| Explainers | `how-it-works/` | Visual introductions for newcomers |
| Tutorials | `getting-started/` | First-run paths (install, first simulation) |
| How-to | `guides/` | Task-oriented workflows |
| Concepts | `concepts/` | Architecture and subsystem explanations |
| Reference | `reference/` | API, config, data schema, lookup |
| Research | `research/` | Devlog and experiment case studies |
| Design | `design/` | RFCs and design proposals |
| Archive | `archive/` | Deprecated or superseded material |

## Filenames

- Use **kebab-case** for new pages: `experiment-runner.md`, not `experiment_runner.md`.
- One `#` title per page; match the title to the H1.

## Links

- Prefer relative links between docs: `[Architecture](concepts/architecture.md)`.
- After moving pages, run `python scripts/check_docs_links.py`.
- Legacy GitHub Pages URLs are preserved via redirect stubs — regenerate with `python scripts/generate_doc_redirects.py` after changing `docs/redirects.yml`.

## Explainer pages

Pages in `how-it-works/` are HTML files with `layout: explainer`. Set `lede`, `deeper`, `previous` and `next` in the
front matter. Styles are in `assets/css/explainer.css` and controls are in `assets/js/explainer.js`.

- **Answer first.** The title is a question, and the lede answers it.
- **One mark, one meaning.** Reuse the `mark-*` classes: a blue circle is an agent, a dark ring marks the agent being
  followed, a pale circle with a purple ring is a child, a green square is food, a gold diamond is a score, and purple
  bars are genes. Red is kept for death.
- **Label every figure.** End each one with a `source` line tagged "Current engine", "Older engine" or "Worked example",
  and say what changed since if the numbers are old.
- **Readable without scripts.** Put the words in the HTML. Hide controls with `hidden` and `data-needs-script`.
- **Check both themes and a phone width.** Colors come from the `--mark-*` variables, which have dark values.

The map replays `assets/data/how-it-works-run.json`. Rebuild it with `python scripts/build_how_it_works_data.py`.

## Redirects

- Manifest: `docs/redirects.yml`
- Generator: `scripts/generate_doc_redirects.py`
- Do not hand-edit generated stubs under old paths (e.g. `docs/devlog/`, `docs/api_reference.md`).

## Status labels (design RFCs)

Use in `docs/design/README.md`: **Accepted**, **Proposed**, **Reference**.

## CI

- `docs-links` job: internal markdown link check
- `docs-external-links` job: lychee on `docs/` and root entry points (see `.lychee.toml`)
