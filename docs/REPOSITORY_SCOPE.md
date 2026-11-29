# OS1 repository scope

OS1 is an experimental, CPU-first neural-model research runtime. This repository contains reusable software, synthetic examples, tests and documentation. A proposed component is not evidence that it has been implemented or validated.

## Public software roadmap

| Component | Responsibility |
|---|---|
| Runtime | Explicit, bounded inference and model loading |
| Architectures | Configurable neural modules and compatibility checks |
| Training | Explicit training entry points, numerical checks and checkpoint interfaces |
| Memory | Local storage interfaces, with synthetic test data only |
| Habitat | Simulation and model interaction interfaces |
| Evaluation | Reproducible synthetic and appropriately licensed benchmark adapters |
| Tools | Narrow, opt-in MCP interfaces with input validation and resource limits |
| Data | Streaming preprocessing, provenance, split and deduplication utilities |

Prefer an installable Python package with a unified CLI, documented optional dependencies, and tests that run without external accounts or pretrained checkpoints. Avoid import-time side effects, unattended training, hidden network calls and unbounded allocations. Preserve compatibility where practical. The existing packaging work should be reviewed independently before merging.

## What must never be committed

- Personal information, conversations, user profiles, private research notes or memory databases.
- Actual trained weights, checkpoints, optimizer states, private datasets, experiment logs, unpublished evaluation records or operational receipts.
- Credentials, tokens, account-specific configuration, machine identifiers, local absolute paths, private service addresses or deployment information.
- Unreviewed data or third-party material without established redistribution rights.

Only synthetic fixtures, generic configuration examples, public documentation and appropriately licensed reusable code belong in this repository. Do not mirror a workstation, private archive, notebook output directory or research-control workspace. A private branch is not a privacy boundary on a public repository.

## Contribution checklist

1. Review the exact diff for personal information, secrets, private data, paths and generated outputs before staging. Ignore rules are a convenience, not a security control.
2. Use a focused branch and draft pull request. Avoid unrelated changes and do not overwrite existing work.
3. Run bounded, offline synthetic tests where possible. Record tests actually executed and disclose failures or skipped checks.
4. Keep training and external service operations explicitly invoked and separately authorized. No automatic job submissions or real checkpoint downloads in tests.
5. Review provenance, licenses and attribution before adding external material.
6. Keep experimental status distinct from operational capabilities. Require review before promotion or merging.

## Suggested progression

First stabilize the portable runtime and synthetic demonstration. Then add model-agnostic evaluation, numerical regression tests, reproducible training interfaces and constrained tool integrations in separate reviewed changes. The public repository should be useful without access to any private research infrastructure.

If potentially sensitive content is discovered in existing history or repository metadata, stop and request an appropriate review. Deleting a current file alone does not remove historical copies.
