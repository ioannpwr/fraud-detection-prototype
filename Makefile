OMP := $(shell .venv/bin/python -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent / 'lib')")
export DYLD_LIBRARY_PATH := $(OMP):$(DYLD_LIBRARY_PATH)

test:
	.venv/bin/python -m pytest -q

run:
	.venv/bin/python -m fraudproto run

evaluate:
	.venv/bin/python -m fraudproto evaluate
