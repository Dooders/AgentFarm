# AgentFarm documentation

Navigation hub for tutorials, guides, concepts, reference material, and research writeups.

## New here?

1. [A gentle introduction](getting-started/a-gentle-introduction.md) — what an agent is, what the environment is, and a grid example (shareable file: [intro-explainer.mp4](assets/intro-explainer.mp4))
2. [Installation](getting-started/installation.md)
3. [First simulation](getting-started/first-simulation.md)
4. [Architecture overview](concepts/architecture.md)

## By role

| Role | Start here |
|------|------------|
| **User / researcher** | [Experiments catalog](research/experiments-catalog.md) · [Devlog](research/devlog/index.md) · [Experiment quickstart](getting-started/experiments-quickstart.md) |
| **Developer** | [Development setup](guides/development-setup.md) · [Continuous integration](guides/continuous-integration.md) · [CONTRIBUTING](../CONTRIBUTING.md) · [Architecture](concepts/architecture.md) |
| **Maintainer** | [Release process](RELEASE.md) · [Continuous integration](guides/continuous-integration.md) · [Milestone 0.2.0](milestones/0.2.0.md) |
| **Operator** | [Deployment](guides/deployment.md) · [Logging](guides/logging.md) · [Monitoring](guides/monitoring.md) |

## Getting started

- [A gentle introduction](getting-started/a-gentle-introduction.md)
- [Installation](getting-started/installation.md)
- [First simulation](getting-started/first-simulation.md)
- [Experiment quickstart](getting-started/experiments-quickstart.md)

## Guides

- [Configuration](reference/config/configuration_guide.md)
- [Usage examples](guides/usage-examples.md)
- [PettingZoo AEC adapter](guides/pettingzoo-adapter.md)
- [Experiment runner](guides/experiment-runner.md)
- [Experiment analysis](guides/experiment-analysis.md)
- [Deterministic simulations](guides/deterministic-simulations.md)
- [Notarizing a run (FarmNotary)](guides/farm-notary.md)
- [Pre-registration manifests](guides/preregistration.md)
- [Neural recombination](guides/neural-recombination.md) · [Runbook](guides/neural-recombination-runbook.md)
- [Genetics analysis](guides/genetics-analysis.md)

## Concepts

- [A gentle introduction](getting-started/a-gentle-introduction.md)
- [Architecture](concepts/architecture.md)
- [Actions](concepts/actions.md) · [Observation channels](concepts/observation-channels.md)
- [Spatial indexing](concepts/spatial/spatial_indexing.md)
- [Deep Q-learning](concepts/deep-q-learning.md)

## Reference

- [API reference](reference/api-reference.md)
- [Configuration](reference/config/configuration_guide.md) · [Data API](reference/data/data_api.md)
- [Analysis modules](reference/analysis/modules/README.md)
- [Glossary](reference/glossary.md) · [IPC API (planned UI)](reference/ipc-api.md)

## Research

- [A gentle introduction](getting-started/a-gentle-introduction.md)
- [Experiments catalog](research/experiments-catalog.md)
- [Devlog](research/devlog/index.md)
- [Consensus paradigms](research/experiments/consensus_paradigms.md)
- [Engine review (2026-11)](research/reviews/2026-11-engine-review/README.md) — correctness, profiling and methodology audit with tracked remediation issues
- [Engine changes](research/engine-changes.md) — merges that change whether two simulation runs are comparable

## Design & archive

- [Design RFCs](design/README.md)
- [Agents and decisions (proposal)](design/proposals/agents-and-decisions.md)
- [On-chain run provenance](design/onchain_run_provenance.md)
- [Documentation style guide](STYLE.md)
- [Archived features](archive/features/) · [Archived analysis notes](archive/analysis-extensions/)

Legacy GitHub Pages URLs (`/devlog/`, `/api_reference/`, etc.) redirect via stubs in `docs/redirects.yml` — regenerate with `python scripts/generate_doc_redirects.py`.

## Package docs

Module-local READMEs under `farm/` (for example [logging](../farm/utils/logging/README.md)).
