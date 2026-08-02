# LICENSES

Every model weight, dataset, and corpus this build downloads, with its license.
Required by §3 of the build brief. Preference order: MIT / Apache-2.0 / CC0 /
CC-BY.

## Models

| Artifact | Source | License | Used for | Status |
|---|---|---|---|---|
| *(populated during P1 as each candidate is actually downloaded)* | | | | |

## Datasets

| Dataset | Source | License | Used for | Status |
|---|---|---|---|---|
| *(populated during P4)* | | | | |

## Software dependencies

Toolchain licenses are recorded via the lockfiles rather than restated here:
- Python: `requirements.txt` (83 pinned packages).
- Rust: `rust/orchestrator/Cargo.lock`.

Both are permissive-only by construction; anything copyleft that would attach to
distributed artifacts is called out explicitly in this file if it ever enters the
dependency graph.

## Deliberate exclusions

| Artifact | Why excluded |
|---|---|
| Any HF repo behind a gated license (e.g. Gemma, Llama) | Would require `HF_TOKEN`, which is not set. Excluding them keeps the build credential-free and reproducible from a clean clone. See `BLOCKED.md`. |
