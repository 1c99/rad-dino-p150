"""Write the card's speed rows from packaging/evidence/p150/wavefive-r7-9700x/speed_table.json (bench.py --speed-table).

    PYTHONPATH=code .venv/bin/python packaging/speed_table.py               # print the rows
    PYTHONPATH=code .venv/bin/python packaging/speed_table.py --write-card  # put them in tt-model.yaml card.performance
    PYTHONPATH=code .venv/bin/python packaging/speed_table.py --check       # exit 1 if the card differs

Without the JSON every row reads "runs on p150; not yet run". Only rows measured on a p150 show a time; a row
measured on ttsim never does. Not shipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from tt_rad_dino import speed  # noqa: E402

TABLE = ROOT / "packaging" / "evidence" / "p150" / "wavefive-r7-9700x" / "speed_table.json"
CARD = ROOT / "tt-model.yaml"
BEGIN, END = "<!-- speed-table:begin -->", "<!-- speed-table:end -->"
INDENT = "    "


def rows(table_path: Path = TABLE) -> list[str]:
    t = json.loads(table_path.read_text()) if table_path.is_file() else None
    if t is not None and t.get("schema") != speed.SCHEMA:
        raise SystemExit(f"{table_path}: schema {t.get('schema')!r}, expected {speed.SCHEMA!r}")
    return speed.render(t)


def splice(card: str, lines: list[str]) -> str:
    head, sep, rest = card.partition(INDENT + BEGIN)
    _, sep2, tail = rest.partition(INDENT + END)
    if not sep or not sep2:
        raise SystemExit(f"{CARD.name}: no {BEGIN} ... {END} block")
    body = "".join(f"{INDENT}{line}\n" for line in lines)
    return f"{head}{INDENT}{BEGIN}\n{body}{INDENT}{END}{tail}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", type=Path, default=TABLE)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write-card", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    lines = rows(a.table)
    card = CARD.read_text()
    new = splice(card, lines)
    if a.check:
        if new != card:
            print(f"FAIL {CARD.name}: speed rows differ from {a.table.name}; run with --write-card")
            return 1
        print(f"ok   {CARD.name}: speed rows match {a.table.relative_to(ROOT) if a.table.is_file() else 'no table (not yet run)'}")
        return 0
    if a.write_card:
        CARD.write_text(new)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
