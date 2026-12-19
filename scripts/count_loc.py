"""Print lines of code per implementation (see afb_bench/loc.py for what is counted)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from afb_bench.loc import count_all  # noqa: E402

if __name__ == "__main__":
    print("| implementation | lines of code |\n|---|---:|")
    for name, n in count_all().items():
        print(f"| {name} | {n} |")
