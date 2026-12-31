"""
Sphinx configuration for the AJISAI documentation.

Build locally with:
    cd docs && make html
    open _build/html/index.html
"""
from __future__ import annotations

import os
import sys

# Add the repository root to sys.path so that ``import ajisai`` works during
# autodoc generation, regardless of whether the package has been pip-installed.
sys.path.insert(0, os.path.abspath(".."))

import ajisai  # noqa: E402  (placed after sys.path mutation)


# ---------------------------------------------------------------------------
# Project information
# ---------------------------------------------------------------------------
project = "AJISAI"
author = "Masayuki Yamaguchi and the AJISAI development team"
copyright = "2026, Masayuki Yamaguchi"
release = ajisai.__version__
version = ".".join(release.split(".")[:2])  # short X.Y version


# ---------------------------------------------------------------------------
# General Sphinx configuration
# ---------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",         # pull docstrings into the API reference
    "sphinx.ext.autosummary",     # tables of module/class contents
    "sphinx.ext.napoleon",        # parse NumPy/Google-style docstrings
    "sphinx.ext.intersphinx",     # cross-link to numpy/casa/astropy docs
    "sphinx.ext.viewcode",        # source code links in API pages
    "sphinx.ext.mathjax",         # render LaTeX math
    "myst_parser",                # Markdown sources via MyST-Parser
]

# Files Sphinx will pick up as documents.
source_suffix = {
    ".rst": "restructuredtext",
    ".md":  "markdown",
}

master_doc = "index"
language = "en"

# Build settings
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]


# ---------------------------------------------------------------------------
# Autodoc / autosummary configuration
# ---------------------------------------------------------------------------
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",   # follow source code order, not alphabetical
    "undoc-members": False,
    "show-inheritance": True,
    "inherited-members": False,
}
autodoc_typehints = "description"  # render type hints in the description block
autosummary_generate = True
autoclass_content = "both"         # combine __init__ docstring with class doc
# ``pd.DataFrame`` in a signature is the class pandas documents as
# ``pandas.DataFrame`` (its module path pandas.core.frame is not in the
# pandas inventory).
autodoc_type_aliases = {"pd.DataFrame": "pandas.DataFrame"}


# ---------------------------------------------------------------------------
# Napoleon (NumPy- and Google-style docstring parsing)
# ---------------------------------------------------------------------------
# Functions, methods and classes are written in NumPy style (core, ms_utils,
# solint, plotting) or Google style (``Args:`` / ``Returns:`` / ``Raises:``;
# ampstage, convergence, mlphase, perant). Both are parsed.
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_use_param = True
napoleon_use_rtype = True


# ---------------------------------------------------------------------------
# MyST-Parser (Markdown) options
# ---------------------------------------------------------------------------
myst_enable_extensions = [
    "colon_fence",      # ::: code blocks (alternative to triple-backtick)
    "deflist",          # definition lists
    "dollarmath",       # $...$ and $$...$$ equations
    "fieldlist",        # field lists
    "substitution",     # variable substitution
    "tasklist",         # GitHub-style task lists
]
# 'linkify' (auto-convert URLs to links) requires the linkify-it-py package.
# Enable only if that package is importable, so docs build cleanly on minimal
# environments.
try:
    import linkify_it  # noqa: F401
    myst_enable_extensions.append("linkify")
except ImportError:
    pass
myst_heading_anchors = 3


# ---------------------------------------------------------------------------
# Intersphinx mapping
# ---------------------------------------------------------------------------
intersphinx_mapping = {
    "python":     ("https://docs.python.org/3/",                       None),
    "numpy":      ("https://numpy.org/doc/stable/",                    None),
    "pandas":     ("https://pandas.pydata.org/docs/",                  None),
    "astropy":    ("https://docs.astropy.org/en/stable/",              None),
    "matplotlib": ("https://matplotlib.org/stable/",                   None),
}


# ---------------------------------------------------------------------------
# HTML output
# ---------------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = f"AJISAI {release}"
html_short_title = "AJISAI"
html_show_sourcelink = True
html_show_sphinx = False
html_copy_source = False

html_theme_options = {
    "collapse_navigation": False,
    "sticky_navigation": True,
    "navigation_depth": 3,
    "titles_only": False,
    "logo_only": False,
}


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
# Show "Edit on GitHub" link
html_context = {
    "display_github": True,
    "github_user": "Y-Masayuki",
    "github_repo": "AJISAI",
    "github_version": "main",
    "conf_py_path": "/docs/",
}

# Suppress warnings for missing references in CASA-only code paths
nitpicky = False
# Type names that cannot resolve in a nitpicky build (``-n``, as CI runs it).
nitpick_ignore = [
    # The annotations of the ``__init__`` of a plain (non-dataclass) class
    # reach autodoc as the strings written in the source
    # (``from __future__ import annotations``): ajisai.solint.loss_table and
    # ajisai.perant.G2Pair. The classes meant are numpy.ndarray and
    # ajisai.solint.VisSummary, Geometry and Split.
    ("py:class", "np.ndarray"),
    ("py:class", "_so.VisSummary"),
    ("py:class", "_so.Geometry"),
    ("py:class", "'_so.Split'"),
    # Words of the numpydoc type syntax in ajisai.ms_utils.pick_cell_imsize
    # ("str, optional", "str or sequence of str") and
    # ajisai.core.gaincal_every_observation ("callable, optional"), not classes.
    ("py:class", "optional"),
    ("py:class", "callable"),
    ("py:class", "sequence"),
    # The type alias of the stage-growth half reader (a Callable), named in the
    # signature of ajisai.core.AJISAI.
    ("py:class", "StageHalfReader"),
]
suppress_warnings = ["autodoc.import_object"]


# ---------------------------------------------------------------------------
# Attribute docstrings
# ---------------------------------------------------------------------------
def _attribute_text_as_written(app, what, name, obj, options, lines):
    """Keep an attribute's comment as written.

    Napoleon reads the words before the first colon of an attribute
    docstring as its type, so ``#: Tolerance of the solve: ...`` would show
    "Tolerance of the solve" as a type. AJISAI's attribute comments carry no
    inline type (autodoc shows the annotation in the signature line), so each
    ``:type:`` field Napoleon added is put back in front of the text, in the
    order the passes split it off. Runs after Napoleon (priority 600 > 500).
    """
    if what not in ("attribute", "data"):
        return
    labels = [line[len(":type: "):] for line in lines if line.startswith(":type: ")]
    if not labels:
        return
    text = [line for line in lines if not line.startswith(":type: ")]
    while text and not text[-1].strip():
        text.pop()
    first = next((i for i, line in enumerate(text) if line.strip()), None)
    prefix = "".join(label + ": " for label in labels)
    if first is None:
        text = [prefix.rstrip()]
    else:
        text[first] = prefix + text[first]
    lines[:] = text


def setup(app):
    app.connect("autodoc-process-docstring", _attribute_text_as_written, priority=600)
