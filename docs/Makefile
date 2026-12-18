SPHINXOPTS  ?=
SPHINXBUILD ?= sphinx-build
SOURCEDIR   = .
BUILDDIR    = _build

.PHONY: help html strict notebooks docs clean

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

html:
	$(SPHINXBUILD) -b html "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS) $(O)
	@echo "Build finished. Open $(BUILDDIR)/html/index.html"

# The CI check: every warning is an error.
strict:
	$(SPHINXBUILD) -W --keep-going -E -a -b html "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS) $(O)

# Execute the tutorial notebooks in place (their outputs are committed).
notebooks:
	python tools/run_notebooks.py

docs: notebooks strict

clean:
	rm -rf $(BUILDDIR)
