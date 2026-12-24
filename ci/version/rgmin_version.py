"""The release version and date that the version copies are written from.

`Cargo.toml` `[package] version` is the one source. The date is
`RGMIN_RELEASE_DATE` when a release bump sets it, else the
`date-released` already in `CITATION.cff`, so a drift check is stable.
cogapp imports this module (`cog -I ci/version`), and so do
`sync_json_versions.py` and `check_lock_versions.py`.
"""

import datetime
import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
VERSION = _manifest["package"]["version"]
RUST_VERSION = _manifest["package"]["rust-version"]
_deps = _manifest["dependencies"]
TUTORIAL_DEPS = (
    f"rgmin@={VERSION} ndarray@{_deps['ndarray']} eindir-core@{_deps['eindir-core']['version']}"
)

_SEMVER = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", VERSION)
if _SEMVER is None:
    raise RuntimeError(f"Cargo.toml version {VERSION!r} is not X.Y.Z")
MAJOR, MINOR, PATCH = (int(part) for part in _SEMVER.groups())

_DATE = re.compile(r'^date-released:\s*"?(\d{4}-\d{2}-\d{2})"?', re.MULTILINE)
_found = _DATE.search((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
if _found is None:
    raise RuntimeError("CITATION.cff has no date-released")
RELEASE_DATE = os.environ.get("RGMIN_RELEASE_DATE", _found.group(1))
if re.fullmatch(r"\d{4}-\d{2}-\d{2}", RELEASE_DATE) is None:
    raise RuntimeError("RGMIN_RELEASE_DATE must be YYYY-MM-DD")

_day = datetime.date.fromisoformat(RELEASE_DATE)
# "29 November 2026": English month names, independent of the locale.
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
RELEASE_DATE_LONG = f"{_day.day} {_MONTHS[_day.month - 1]} {_day.year}"
