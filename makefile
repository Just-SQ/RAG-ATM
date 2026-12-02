PYTHON = uv run python
SRC    = src

install:
	uv sync

run:
	$(PYTHON) -m $(SRC) $(ARGS)

debug:
	$(PYTHON) -m pdb -m $(SRC) $(ARGS)

clean:
	rm -rf __pycache__ */__pycache__ .mypy_cache .ruff_cache

lint:
	uv run flake8 $(SRC)
	uv run mypy $(SRC) --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

format:
	uv run ruff format $(SRC)

.PHONY: install run debug clean lint lint-strict format