PYTHON ?= python3
SANITY = $(PYTHON) -m unittest discover -s tests -p test_repo_sanity.py

.PHONY: check lint audit-privacy verify-checksums quick-match

check:
	$(SANITY) -v

lint:
	$(SANITY) -v -k syntax

audit-privacy:
	$(SANITY) -v -k privacy_and_assets

verify-checksums:
	$(SANITY) -v -k checkpoint_checksums

quick-match:
	bash scripts/eval/run_quick_match.sh
