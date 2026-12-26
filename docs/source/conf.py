"""Sphinx configuration for the rgmin project site."""

from __future__ import annotations

extensions = [
    "sphinxcontrib.bibtex",
    "meerkat.sphinx_site",
]

copyright = "2024--present, Rohit Goswami"
html_logo = "_static/rgmin-notext-light.webp"
html_baseurl = "https://rgmin.rgoswami.me/"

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

html_theme_options = {
    "accent_color": "indigo",
    "light_logo": "_static/rgmin-notext-light.webp",
    "dark_logo": "_static/rgmin-notext-dark.webp",
}

bibtex_default_style = "unsrt"
