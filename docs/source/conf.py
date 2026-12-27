# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import datetime
import os
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as packageVersion

from docutils import nodes

# make the package importable when building the docs from a source checkout
# without installing it (on Read the Docs, OptiCommPy is installed with pip)
sys.path.insert(0, os.path.abspath("../.."))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "OptiCommPy"
copyright = (
    f"2023-{datetime.date.today().year}, Edson P. da Silva, Adolfo F. Herbster"
)
author = "Edson P. da Silva, Adolfo F. Herbster, Carlos D. F. da Silva, Joaquin Matres"

# The full version (release) and the short X.Y version are taken from the
# installed package, so that they always match setup.py.
try:
    release = packageVersion("OptiCommPy")
except PackageNotFoundError:
    release = "unknown"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.todo",
    "sphinx.ext.coverage",
    "sphinx.ext.mathjax",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "nbsphinx",
    "nbsphinx_link",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

language = "en"

# The root toctree document.
root_doc = "index"

# The reST default role (used for this markup: `text`) to use for all documents.
default_role = "autolink"

# If true, '()' will be appended to :func: etc. cross-reference text.
add_function_parentheses = False

# If true, the current module name will be prepended to all description
# unit titles (such as .. function::).
add_module_names = False

# -- Extensions configuration ------------------------------------------------

autosummary_generate = True  # Turn on sphinx.ext.autosummary

# The GPU modules depend on CuPy, which requires CUDA and is not available on
# the Read the Docs build servers: mock it so that their API is documented.
autodoc_mock_imports = ["cupy", "cupyx"]

# Links to the documentation of the packages OptiCommPy builds upon
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# The example notebooks are stored with their outputs and some of them need a
# GPU, so they are rendered as they are and never executed during the build.
nbsphinx_execute = "never"

# Links to the notebook, shown at the top of its page
nbsphinx_prolog = r"""
{% set notebook = env.docname.split("/")[-1] + ".ipynb" %}

.. note::

   This page is a static view of the notebook ``{{ notebook }}``.
   `Run it in Google Colab <https://colab.research.google.com/github/edsonportosilva/OptiCommPy/blob/main/examples/{{ notebook }}>`__
   or `see it on GitHub <https://github.com/edsonportosilva/OptiCommPy/blob/main/examples/{{ notebook }}>`__.
"""

# Anchors for the links to the sections of the Markdown pages
myst_heading_anchors = 3

# The ePub format cannot package the notebook (.ipynb) copies that nbsphinx
# provides for download in the HTML output: they are skipped silently.
suppress_warnings = ["epub.unknown_project_files"]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = f"OptiCommPy {version}"
html_favicon = "_static/favicon.ico"
html_theme_options = {
    "logo": {
        "image_light": "_static/logo_light.webp",
        "image_dark": "_static/logo_dark.webp",
        "alt_text": "OptiCommPy",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/edsonportosilva/OptiCommPy",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/OptiCommPy/",
            "icon": "fa-brands fa-python",
        },
    ],
    "show_toc_level": 2,
    "navigation_with_keys": False,
}
html_sidebars = {"index": [], "about": [], "examples": []}

# Canonical URL of the docs (set by Read the Docs for the version being built)
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")

# -- Equations ---------------------------------------------------------------


def unwrapTaggedEquations(app, doctree, docname):
    r"""
    Keep the equations with tags out of the split environment.

    Sphinx writes the equations that contain a line break (``\\``), such as the ones
    with matrices or cases, inside a ``split`` environment, where MathJax does not
    accept ``\tag``. These equations already have their own environment (``aligned``,
    ``cases``, ``bmatrix``, ...), so they are written as they are.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Sphinx application.
    doctree : docutils.nodes.document
        Content of the page, modified in place.
    docname : str
        Name of the page.
    """
    if app.builder.format != "html":
        return

    for node in doctree.findall(nodes.math_block):
        equation = node.astext()
        noWrap = node.get("no-wrap", node.get("nowrap", False))

        if r"\tag" in equation and r"\\" in equation and not noWrap:
            node.children = [nodes.Text(rf"\[{equation}\]")]
            node["no-wrap"] = node["nowrap"] = True


def setup(app):
    """Register the functions of this file in Sphinx."""
    app.connect("doctree-resolved", unwrapTaggedEquations)
