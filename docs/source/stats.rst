===========================
Usage & Adoption Statistics
===========================


.. contents::

Public, aggregate adoption and distribution metrics for ``rgmin`` are refreshed automatically each week from public registry and scholarly APIs.
Machine-readable snapshot (including longitudinal history): `stats.json <https://rgmin.rgoswami.me/_static/stats.json>`_.

.. note::

   **Privacy guarantee**: ``rgmin`` contains **zero** runtime telemetry and never phones home. All figures below come exclusively from public package registries (crates.io, PyPI), GitHub, and cookieless Antics documentation aggregates.

.. list-table:: Adoption Summary
   :header-rows: 1
   :widths: auto

   * - Metric
     - Value
     - Scope
   * - **Total Downloads**
     - **44,722**
     - crates.io + PyPI + GitHub + Zenodo
   * - **GitHub Community**
     - **0 stars | 1 forks**
     - 3 releases (v1.1.2)
   * - **Scholarly Citations**
     - **0**
     - 1 tracked DOI(s)
   * - **Docs Traffic (30d)**
     - **68 views**
     - 38 visitor-days (Antics)

.. figure:: /_static/adoption_summary.svg
   :alt: Bar chart of rgmin cumulative downloads by distribution channel
   :align: center
   :width: 100%

   Cumulative tracked downloads as of 2026-12-18 UTC (updated weekly via GitHub Actions).

1 Package Registries & Releases
-------------------------------

.. table::

    +----------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------------+
    | Channel                                                              | Package / Artifact              | Latest     | Total Downloads | Recent / Notes            |
    +======================================================================+=================================+============+=================+===========================+
    | `crates.io <https://crates.io/crates/rgmin>`_                        | ``rgmin``                       | ``1.3.0``  | 35,670          | 35,670 (90d), 16 versions |
    +----------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------------+
    | `PyPI <https://pypi.org/project/rgmin/>`_                            | ``rgmin``                       | ``1.3.0``  | 9,040           | 9,040 (30d), 12 releases  |
    +----------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------------+
    | `GitHub Releases <https://github.com/OmniPotentRPC/rgmin/releases>`_ | ``Release assets & installers`` | ``v1.1.2`` | 0               | 3 tagged releases         |
    +----------------------------------------------------------------------+---------------------------------+------------+-----------------+---------------------------+

2 Scholarly Impact & Reproducibility Archives
---------------------------------------------

.. table::

    +------------------------+--------------------------------------------------------------------------+-----------------------------+------------------------------+
    | Source                 | Identifier                                                               | Citations / Downloads       | Views / Notes                |
    +========================+==========================================================================+=============================+==============================+
    | rgmin                  | `doi:10.5281/zenodo.24437655 <https://doi.org/10.5281/zenodo.24437655>`_ | 0 (Crossref) / 0 (OpenAlex) | paper                        |
    +------------------------+--------------------------------------------------------------------------+-----------------------------+------------------------------+
    | Zenodo Concept Archive | `doi:10.5281/zenodo.24437655 <https://doi.org/10.5281/zenodo.24437655>`_ | 12 unique downloads         | 26 unique views all versions |
    +------------------------+--------------------------------------------------------------------------+-----------------------------+------------------------------+

3 Documentation Traffic
-----------------------

Documentation pages on ``rgmin.rgoswami.me`` use cookieless, privacy-respecting `Antics <https://antics.turtletech.us/>`_ analytics. View the live read-only public dashboard: `Antics public dashboard <https://antics.turtletech.us/share/6fd8787f-bd59-4692-aa09-a0e2784afaba>`_.

.. table::

    +-----------------------+-------+
    | Metric (30d snapshot) | Count |
    +=======================+=======+
    | Visitor-days          |    38 |
    +-----------------------+-------+
    | Pageviews             |    68 |
    +-----------------------+-------+

.. table::

    +------------------------------+--------------+-----------+
    | Top Documentation Pages      | Visitor-days | Pageviews |
    +==============================+==============+===========+
    | ``Crawler``                  |           19 |        38 |
    +------------------------------+--------------+-----------+
    | ``/``                        |           12 |        28 |
    +------------------------------+--------------+-----------+
    | ``/contributing/index.html`` |            1 |         2 |
    +------------------------------+--------------+-----------+

4 Updating These Statistics
---------------------------

This page and ``docs/source/_static/stats.json`` are regenerated automatically each week by ``.github/workflows/update_stats.yml`` using ``TurtleTech-ehf/meerkat``.
Last updated: **2026-12-18T10:46:27Z**.
