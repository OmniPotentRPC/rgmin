# Usage & Adoption Statistics

Public, aggregate adoption and distribution metrics for `rgmin` are refreshed automatically each week from public registry and scholarly APIs. Machine-readable snapshot (including longitudinal history): [stats.json](https://rgmin.rgoswami.me/_static/stats.json) / [stats.capnp.bin](https://rgmin.rgoswami.me/_static/stats.capnp.bin).

## Package Registries & Releases

| Channel | Package / Artifact | Latest | Total Downloads | Recent / Notes |
|----|----|----|----|----|
| [crates.io](https://crates.io/crates/rgmin) | `rgmin` | `2.2.2` | 50,177 | 50,177 (90d), 28 versions, 5 dependents |
| [PyPI](https://pypi.org/project/rgmin/) | `rgmin` | `2.2.1` | 18,804 | 18,804 (30d), 21 releases |
| [GitHub Releases](https://github.com/OmniPotentRPC/rgmin/releases) | `Release assets & installers` | `v1.1.2` | 0 | 3 tagged releases |

## Scholarly Impact & Reproducibility Archives

| Source | Identifier | Citations / Downloads | Views / Notes |
|----|----|----|----|
| rgmin | [<doi:10.5281/zenodo.24437655>](https://doi.org/10.5281/zenodo.24437655) | 0 (Crossref) / 0 (OpenAlex) | paper |
| Zenodo Concept Archive | [<doi:10.5281/zenodo.24437655>](https://doi.org/10.5281/zenodo.24437655) | 13 unique downloads | 44 unique views all versions |

## Codebase Composition (tokei)

Measured natively with `tokei`: **325,461** source lines of code across **705** files (12,029 comments, 18,292 blanks).

| Language   | Files | Code    | Comments | Blanks | Share |
|------------|-------|---------|----------|--------|-------|
| Rust       | 350   | 167,848 | 2,447    | 11,412 | 51.6% |
| JSON       | 11    | 113,610 | 0        | 0      | 34.9% |
| Python     | 125   | 21,413  | 374      | 3,466  | 6.6%  |
| Org        | 81    | 7,852   | 0        | 1,613  | 2.4%  |
| C++        | 7     | 3,242   | 133      | 222    | 1.0%  |
| C          | 20    | 3,034   | 98       | 213    | 0.9%  |
| SVG        | 7     | 2,581   | 47       | 0      | 0.8%  |
| C++ Header | 4     | 2,310   | 521      | 204    | 0.7%  |
| C Header   | 4     | 1,445   | 1,448    | 132    | 0.4%  |
| Lean       | 19    | 698     | 412      | 170    | 0.2%  |

Repository health: **1,945** commits (1,472 in the last 90d, 1,768 in 365d), **4** authors, **34** tags (latest `v2.2.2`), **10** CI workflow(s), license `MIT`.

## CHAOSS Sustainability & Security

| Metric | Value | Source |
|----|----|----|
| CHAOSS Bus Factor (50% commit share) | 1 | Local git log |
| New Contributors (90d / 365d) | 1 / 3 | Local git log |
| Dependency Freshness (Libyears) | 4.47 libyears (12/17 outdated) | Cargo.lock + crates.io index |
| Software Heritage Archive | `swh:1:snp:99a09e0011598f4a8299551b98525e36fe66b884` | archive.softwareheritage.org |

## FAIR4RS Readiness (8/8)

| Check | Status | Detail |
|----|----|----|
| FRSM-01 (Persistent Identifier (DOI / SWHID)) | PASS | DOI + Software Heritage SWHID present |
| FRSM-02 (Citation Metadata (CITATION.cff / citations.toml)) | PASS | Both CITATION.cff and citations.toml present |
| FRSM-03 (Software Metadata (codemeta.json / package manifest)) | PASS | codemeta.json present |
| FRSM-04 (Open-Source License (SPDX)) | PASS | Detected license: MIT |
| FRSM-05 (Documentation (README & docs/)) | PASS | README and docs/ directory present |
| FRSM-06 (Versioned Releases (Git tags)) | PASS | 34 version tag(s) detected |
| FRSM-07 (Automated Testing / CI) | PASS | 10 GitHub Actions workflow(s) |
| FRSM-08 (Reproducible Lockfile / SBOM Readiness) | PASS | Present: Cargo.lock, pixi.lock |

## Documentation Traffic

Documentation pages on `rgmin.rgoswami.me` use cookieless, privacy-respecting [Antics](https://antics.turtletech.us/) analytics. View the live read-only public dashboard: [Antics public dashboard](https://antics.turtletech.us/share/6fd8787f-bd59-4692-aa09-a0e2784afaba).

| Metric (30d snapshot) | Count |
|-----------------------|-------|
| Visitor-days          | 210   |
| Pageviews             | 320   |

| Top Documentation Pages    | Visitor-days | Pageviews |
|----------------------------|--------------|-----------|
| `Crawler`                  | 150          | 247       |
| `/`                        | 29           | 55        |
| `/changelog.html`          | 3            | 5         |
| `/contributing/index.html` | 2            | 4         |
| `/contributing/`           | 1            | 2         |

## Updating These Statistics

This page and `docs/source/_static/stats.json` are regenerated automatically each week by `.github/workflows/update_stats.yml` using `TurtleTech-ehf/meerkat`. Last updated: **2026-12-28T15:38:33Z**.
