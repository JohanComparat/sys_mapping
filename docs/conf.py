import os
import re
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "sys_mapping"
author = "JohanComparat"
with open(os.path.join(os.path.dirname(__file__), "..", "sys_mapping", "__init__.py")) as _init:
    release = re.search(r'^__version__ = "([^"]+)"', _init.read(), re.M).group(1)
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "myst_nb",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
}

autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "collapse_navigation": False,
    "navigation_depth": -1,
    "titles_only": False,
}
html_static_path = ["_static"]
html_css_files = ["custom.css"]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}
master_doc = "index"
exclude_patterns = ["_build", "jupyter_execute", "tools", "**.ipynb_checkpoints"]

# The tutorial notebooks are rendered from their committed outputs: docs/tools/run_notebooks.py
# executes them (make -C docs notebooks), and Read the Docs executes nothing.
nb_execution_mode = "off"
nb_merge_streams = True
myst_enable_extensions = ["dollarmath", "amsmath"]

suppress_warnings = ["myst.header"]
