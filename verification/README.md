# verification/

Report-blind recompute scripts, one per VERIFIED.md card: `verification/<card>_<exp>.py` (e.g. `c1_exp03.py`).
Each script recomputes a card's headline numbers from the raw run files, so a number in a report is never trusted
because the code that wrote it says so.

## Rules

- **Standard library only.** `json`, `csv`, `math`, `random`, `statistics`, `hashlib`, `pathlib`: no numpy, no torch.
- **Raw files only.** Read the run's JSONL/JSON outputs (`results/<exp>/<stamp>_<id>/`) and the job spec, never a
  summary file, a figure's JSON or anything the analysis code derived.
- **Import nothing from this repo.** Not `curveline`, not `scripts/`. Re-implement the metric from the job spec's
  wording (decision rule, SESOI, readout), not from the analysis code or the write-up.
- **Pin the inputs.** The run dir is a constant at the top; the script prints the sha256 of every file it reads, for
  the card's *Checked* list.
- **Print, don't judge.** Print each recomputed number next to the name the report uses, plus a few raw rows (fixed
  seed, stated as such). Zach compares them with the report and ticks the card.
- Bootstrap intervals use `random.Random(seed)` with the spec's seed and resample whole clusters (the spec's cluster
  unit, e.g. `meta.base`) within strata (templates), as the analysis does; small differences from numpy's draws are
  expected, so compare to the stated precision.
- Agents may draft a script from the job spec; only Zach runs it and edits the card. Scripts are not changed after a
  card cites them: a fix is a new script.

## Template

```python
"""C1 (exp03): <the card's claim in one line>.

Reads only the raw files of RUN and the job spec. No code from this repo is imported.
Run from the repo root:  python verification/c1_exp03.py
"""

import hashlib
import json
from pathlib import Path

RUN = Path("results/exp03_budget_gate/<stamp>_<id>")
SPEC = Path("jobs/exp03_budget_gate/<id>.yaml")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name: str) -> list[dict]:
    path = RUN / name
    print(f"{path}  sha256 {sha256(path)}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    items = rows("items.jsonl")
    ...  # recompute the headline as the spec defines it, print it with its name
```
