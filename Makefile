.PHONY: quality style test build docker-check

COMPOSE ?= $(shell if docker compose version >/dev/null 2>&1; then echo docker compose; else echo docker-compose; fi)

quality:
	ruff check .
	ruff format --check .

style:
	ruff check --fix .
	ruff format .

test:
	python -m pytest

build:
	python -m build
	python -m twine check --strict dist/*.whl dist/*.tar.gz
	python tests/test_packaging.py dist/*.whl dist/*.tar.gz

docker-check:
	$(COMPOSE) config --quiet
	docker build --target runtime-cpu -t know-surgery:0.3.0-cpu .
	docker run --rm --network none know-surgery:0.3.0-cpu python -c 'from pathlib import Path; assert not any(Path(p).exists() for p in (".env", "saves", "data", "emnlp_demo", "artifacts/webui/runs")), "Private files in workbench image"'
	docker run --rm --network none know-surgery:0.3.0-cpu know-surgery doctor
	docker run --rm --network none know-surgery:0.3.0-cpu know-surgery edit -m gpt2 -M FT --prompt Hello --target World --preview
