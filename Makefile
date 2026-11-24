# Thin wrapper around run.py (use `python run.py <task>` directly on Windows).
PY ?= .venv/Scripts/python
.PHONY: env test data pilot features freeze-concepts train bert select eval assets paper reproduce smoke
env test data pilot features freeze-concepts train bert select eval assets paper reproduce smoke:
	$(PY) run.py $@
