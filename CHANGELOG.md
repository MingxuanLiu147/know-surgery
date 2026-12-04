# Changelog

## 0.3.0

- Run an edit, injection or unlearning experiment with short options. Supply an inline example, preview the Hydra configuration or run preflight before executing. Python callers can use `edit`, `inject` and `unlearn`. Existing Hydra commands and `run_surgery` retain their review contract.
- Inspect the local environment with `know-surgery doctor`, browse the YAML catalog with `know-surgery list`, and start the workbench with `know-surgery serve` on port 7860.
- Configuration checks, run traces, editing loops, extension registration and Skill workflows now have smaller modules behind their existing entry points.
- The Python package declares compatible core dependency ranges and `webui`, `reft`, `eval`/`lm-eval`, `gpu`, `all` and `dev` extras. The Linux paper environment keeps its exact runtime pins. Release archives include the compiled WebUI, Hydra configurations, 19 Agent Skills and their workflow scripts.
- Docker provides CUDA and CPU targets and a Compose workbench with persistent results. CI tests the public source, release archives and installed-wheel commands. Version tags publish checksummed downloads and a verified image. PyPI Trusted Publishing is opt-in.
- The English and Chinese homepages cover the reported benchmarks, catalog and quickstart. The tutorials connect short CLI commands to their Hydra configurations, data contracts and extension interfaces.

## 0.2.0

The public release included the unified Hydra CLI and Python API, the paper benchmark protocols, 19 English Agent Skills, the source workbench and a versioned CUDA image. [Release notes](https://github.com/MingxuanLiu147/know-surgery/releases/tag/v0.2.0)
