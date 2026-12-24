PYTHON ?= python

.PHONY: test stage1 lock verify_lock stage3 stage4 stage5 all_post_audit

test:
	pytest -v tests/test_gatekeepers.py

stage1: test
	$(PYTHON) -m src.stage1_fetch_and_compile

lock:
	$(PYTHON) -m src.stage2_lock_master --lock

verify_lock:
	$(PYTHON) -m src.stage2_lock_master --verify

stage3: verify_lock
	$(PYTHON) -m src.stage3_global_grid_model

stage4: verify_lock
	$(PYTHON) -m src.stage4_export_ssot_and_plots

stage5:
	$(PYTHON) -m src.verify_manuscript
	tectonic manuscript/main.tex

all_post_audit: test verify_lock stage3 stage4 stage5
