"""Every runtime and server requirement of pyproject.toml is pinned in requirements.lock at a version it allows.

    .venv/bin/python packaging/check_lock.py      # prints CONSISTENT, exit 0
"""
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
norm = lambda n: n.lower().replace("_", "-")  # noqa: E731
lock = dict(norm(line.strip()).split("==") for line in (ROOT / "requirements.lock").read_text().splitlines()
            if "==" in line and not line.lstrip().startswith("#"))
bad = []
for req in map(Requirement, project["dependencies"] + project["optional-dependencies"]["server"]):
    pinned = lock.get(norm(req.name))
    ok = pinned is not None and req.specifier.contains(Version(pinned), prereleases=True)
    print(f"{'ok ' if ok else 'BAD'} {req} -> {pinned}")
    bad += [] if ok else [str(req)]
print("CONSISTENT" if not bad else f"INCONSISTENT {bad}")
sys.exit(1 if bad else 0)
