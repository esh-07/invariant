# Everything runs on CPU, one thread. `make all` (tests, experiments, figures) takes about 12 minutes on a
# shared 4-core machine; every target can be run on its own.
PY := OMP_NUM_THREADS=1 PYTHONPATH=. python3

.PHONY: test quick checkpoint experiments figures all

test:
	$(PY) -m pytest -q

# Smoke test of every experiment script (writes results/*_quick.json, ignored by git).
quick:
	$(PY) scripts/survey.py --quick
	$(PY) scripts/variation.py --quick
	$(PY) scripts/onpolicy.py --quick
	$(PY) scripts/bench.py --quick

# The checkpoint is committed, so this only runs if it has been deleted. It
# trains for 5 minutes of wall-clock time, so a retrain takes a different
# number of steps and changes every default-ops number in results/.
checkpoints/char-gpt.pt:
	$(PY) scripts/train.py --minutes 5

checkpoint: checkpoints/char-gpt.pt

experiments: checkpoints/char-gpt.pt
	$(PY) scripts/survey.py
	$(PY) scripts/variation.py
	$(PY) scripts/onpolicy.py
	$(PY) scripts/bench.py

# Reads only the committed results/*.json.
figures:
	$(PY) scripts/plots.py
	$(PY) scripts/report.py

all: test experiments figures
