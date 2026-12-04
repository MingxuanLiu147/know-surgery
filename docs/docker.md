# Docker and the reproducible environment

The CUDA image uses the paper's pinned Python runtime. The CPU image uses CPU PyTorch and the WebUI dependencies for configuration previews and CPU-compatible methods. Both include the React interface, the Hydra configuration tree and all 19 Agent Skills. The source workbench is at `/workspace/know-surgery`.

| Route | Command | Use |
|---|---|---|
| Published CUDA image | `docker pull ghcr.io/mingxuanliu147/know-surgery:0.3.0` | Use after the v0.3.0 release workflow publishes the image |
| Local CPU build | `docker build --target runtime-cpu -t know-surgery:0.3.0-cpu .` | Local previews, WebUI and CPU PyTorch |
| Local CUDA build | `docker build --target runtime -t know-surgery:0.3.0 .` | Pinned Linux x86-64 research runtime |
| Compose | `docker compose up --build webui` | Start the local CPU workbench with mounted inputs and persistent state |

The stable release workflow also publishes `:latest`. To see which versions are available, check the image registry and the GitHub releases. [GHCR package](https://github.com/MingxuanLiu147/know-surgery/pkgs/container/know-surgery) · [GitHub releases](https://github.com/MingxuanLiu147/know-surgery/releases)

## Build and preview offline

Build from the checkout root with Docker and network access for the base images and package indexes. The Node 22.18.0 build stage compiles the frontend. The CPU target uses `python:3.11-slim-bookworm`. The default GPU target uses `nvidia/cuda:12.1.1-devel-ubuntu22.04`, Python 3.11.15 and uv 0.13.7. Both use the same Python version constraints. The paper runtime pins include PyTorch 2.4.1, torchvision 0.19.1 and Transformers 4.57.3. [Dockerfile](../Dockerfile) · [Dependency lock](../requirements-know.lock)

```bash
docker build --target runtime-cpu -t know-surgery:0.3.0-cpu .
docker run --rm --network none know-surgery:0.3.0-cpu know-surgery doctor
docker run --rm --network none know-surgery:0.3.0-cpu \
  know-surgery edit -m gpt2 -M FT --prompt Hello --target World --preview
docker run --rm --network none know-surgery:0.3.0-cpu \
  know-surgery operation=edit experiment=edit/model_coverage/gpt2_ft_counterfact --cfg job
```

To validate the Compose configuration, build the CPU target and run both offline checks in one command, use `make docker-check`. Make selects `docker compose` (v2) when available and falls back to `docker-compose` (v1). Set `COMPOSE=docker-compose make docker-check` to select the standalone command explicitly.

## Start the workbench

```bash
mkdir -p models data saves
docker compose up --build webui
```

Open `http://127.0.0.1:7860`. The health endpoint is `/api/v1/health`. The Compose file binds the port to loopback. Model and dataset mounts are read-only. Results appear in `./saves`, and named volumes retain the Hugging Face cache and WebUI job records. Stop the services with `docker compose down`. [Compose configuration](../docker-compose.yml)

Configure `OPENAI_API_KEY` or `DEEPSEEK_API_KEY` in the calling shell or a local `.env` when using those providers. `HF_HOME` selects the container cache mount point. To use one GPU, set `KNOW_SURGERY_TARGET=runtime` and `KNOW_SURGERY_IMAGE=know-surgery:0.3.0`, enable the GPU reservation illustrated under `webui` in the Compose file and install the NVIDIA Container Toolkit on the host. [Docker GPU reservations](https://docs.docker.com/compose/how-tos/gpu-support/)

Use the same mounts in a one-off CLI container.

```bash
docker compose --profile cli run --rm cli list models
docker compose --profile cli run --rm cli edit -m gpt2 -M FT \
  --prompt 'The capital of France is' --target Berlin --subject France --preview
```

## Mount a model and dataset

Place a local GPT-2 model in `./models/gpt2` and the CounterFact JSON in `./data/counterfact.json`. The example uses the locally built CUDA target. GPU execution needs a compatible NVIDIA driver and the NVIDIA Container Toolkit.

```bash
docker build --target runtime -t know-surgery:0.3.0 .
docker run --rm --gpus all --network none \
  -v "$PWD/models:/models:ro" -v "$PWD/data:/inputs:ro" -v "$PWD/saves:/results" \
  know-surgery:0.3.0 know-surgery edit -e edit/model_coverage/gpt2_ft_counterfact \
  -m /models/gpt2 -d /inputs/counterfact.json -n 1 -t local-ft \
  -o /results/local-ft --offline --preflight
```

Inspect the model, layer and data checks. Use the same inputs, task name and output directory with `--reviewed-config HASH` to execute. `--yes` accepts a valid review and records it in the run directory. [Editing guide](editing.md)

## Install the paper environment with uv

From a Linux x86-64 checkout with a compatible NVIDIA driver, install the full lock. The editable project entry uses the current checkout. The lock includes exact transitive dependency versions and optional runtime and development packages.

```bash
uv python install 3.11.15
uv venv --python 3.11.15 .venv
uv pip install --python .venv/bin/python -r requirements-know.lock
. .venv/bin/activate
know-surgery doctor
```

For a development install on CPU, use `uv pip install --torch-backend cpu -e '.[webui,dev]'` in an active environment. The corresponding CUDA 12.1 backend for the paper's PyTorch 2.4.1 is `cu121`. To regenerate the Linux paper lock, use `uv pip compile requirements-know.in --python 3.11 --no-annotate --no-header -o requirements-know.lock`. The existing lock supplies the previous resolutions. [uv locking](https://docs.astral.sh/uv/pip/compile/) · [PyTorch backend compatibility](https://pytorch.org/get-started/previous-versions/)

## Release artifacts and PyPI

Each version tag checks source and wheel tests, verifies both Python archives, and publishes the wheel, sdist, lock and `SHA256SUMS` as GitHub Release assets. Download them together and run `sha256sum --check SHA256SUMS` from that directory. The release job checks the image offline before publishing to GHCR. [Release workflow](../.github/workflows/release.yml)

Maintainers can enable PyPI after registering a Trusted Publisher for owner `MingxuanLiu147`, repository `know-surgery`, workflow `release.yml` and GitHub environment `pypi`. Set the repository Actions variable `ENABLE_PYPI_PUBLISH` to `true` to enable the job for future version tags. It uses GitHub OIDC and publishes the same verified archives. [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
