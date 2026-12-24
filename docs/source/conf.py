#!/usr/bin/env python3

import os

project = "rgmin"
copyright = "2024--present, Rohit Goswami"
author = "Rohit Goswami"
html_logo = "_static/rgmin-notext-light.webp"

extensions = [
    "sphinxcontrib.bibtex",
    "sphinx.ext.intersphinx",
]
try:
    import sphinxcontrib_rust  # noqa: F401
    import sphinx_rustdoc_postprocess  # noqa: F401

    extensions.extend(["sphinxcontrib_rust", "sphinx_rustdoc_postprocess"])
except ImportError:
    pass
try:
    import sphinx_sitemap  # noqa: F401

    extensions.append("sphinx_sitemap")
except ImportError:
    pass

templates_path = ["_templates"]
exclude_patterns = []

intersphinx_timeout = 5

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "rgdesc": ("https://rgdesc.rgoswami.me", None),
    "rgsaddle": ("https://rgsaddle.rgoswami.me", None),
    "rgsafemath": ("https://rgsafemath.rgoswami.me", None),
    "rgconf": ("https://rgconf.rgoswami.me", None),
    "rgpot": ("https://rgpot.rgoswami.me", None),
    "eon": ("https://eondocs.org", None),
}

rust_crates = {
    "rgmin": os.path.abspath("../../"),
}
rust_doc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crates")
rust_rustdoc_fmt = "rst"
rust_generate_mode = "always"

rustdoc_postprocess_toctree_target = "reference/rust-api.rst"
rustdoc_postprocess_toctree_rst = """
Rust API
--------

.. toctree::
   :maxdepth: 2

   ../crates/rgmin/lib
"""

html_theme = "shibuya"
html_static_path = ["_static"]
html_baseurl = "https://rgmin.rgoswami.me/"
sitemap_url_scheme = "{link}"
html_extra_path = ["robots.txt", "../../llms.txt", "llms-full.txt"]

html_theme_options = {
    "github_url": "https://github.com/OmniPotentRPC/rgmin",
    "accent_color": "indigo",
    "show_ai_links": False,
    "dark_code": True,
    "globaltoc_expand_depth": 1,
    "light_logo": "_static/rgmin-notext-light.webp",
    "dark_logo": "_static/rgmin-notext-dark.webp",
    "nav_links": [
        {
            "title": "Ecosystem",
            "children": [
                {
                    "title": "rgdesc",
                    "url": "https://rgdesc.rgoswami.me",
                    "summary": "Differentiable descriptors and Levi-Civita pullback metrics",
                },
                {
                    "title": "rgsaddle",
                    "url": "https://rgsaddle.rgoswami.me",
                    "summary": "Band, min-mode, and IRC sessions over rgmin",
                },
                {
                    "title": "rgsafemath",
                    "url": "https://rgsafemath.rgoswami.me",
                    "summary": "Certified compensated reductions, dd64, and Ozaki GEMM",
                },
                {
                    "title": "rgconf",
                    "url": "https://rgconf.rgoswami.me",
                    "summary": "Canonical Cap'n Proto configuration schemas and resolver",
                },
                {
                    "title": "GPRidge",
                    "url": "https://gpridge.rgoswami.me",
                    "summary": "Gaussian-process surrogate acceleration for saddle search",
                },
                {
                    "title": "rgpot",
                    "url": "https://rgpot.rgoswami.me",
                    "summary": "Potential-energy library and RPC server",
                },
                {
                    "title": "cpmdc",
                    "url": "https://cpmdc.rgoswami.me",
                    "summary": "C ABI for embedding OpenCPMD with Cap'n Proto parameters",
                },
                {
                    "title": "eOn",
                    "url": "https://eondocs.org",
                    "summary": "Saddle-point search on potential energy surfaces",
                },
                {
                    "title": "readcon-core",
                    "url": "https://lode-org.github.io/readcon-core/",
                    "summary": "CON frames; chemfiles import is a feature",
                },
                {
                    "title": "linkcell",
                    "url": "https://docs.rs/linkcell",
                    "summary": "Periodic MIC and linked-cell neighbours",
                },
                {
                    "title": "scimap",
                    "url": "https://scimap.rgoswami.me",
                    "summary": "Live scientific software dependency cross-section",
                },
                {
                    "title": "Research Portal",
                    "url": "https://research.rgoswami.me",
                    "summary": "Publications, open-source software, and research notes",
                },
            ],
        },
    ],
}

html_context = {
    "source_type": "github",
    "source_user": "OmniPotentRPC",
    "source_repo": "rgmin",
    "source_version": "main",
    "source_docs_path": "/",
}

html_sidebars = {
    "**": [
        "sidebars/localtoc.html",
        "sidebars/repo-stats.html",
        "sidebars/edit-this-page.html",
    ],
}

html_css_files = [
    "custom.css",
]

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "unsrt"
