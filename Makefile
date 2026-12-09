.PHONY: quality style

check_dirs := src scripts setup.py setup_data.py webui/backend tests

quality:
	ruff check $(check_dirs)
	ruff format --check $(check_dirs)

style:
	ruff check $(check_dirs) --fix
	ruff format $(check_dirs)
