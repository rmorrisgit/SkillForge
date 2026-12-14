"""Compose the predictive human references (score-only sources) into complete skill sources: `python -m diagnostics.references.build`."""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from skillforge.predictive.language import compose  # noqa: E402

for p in sorted(glob.glob(os.path.join(ROOT, "diagnostics", "references", "*.score.py"))):
    out = p.replace(".score.py", ".skill.py")
    open(out, "w", encoding="utf-8").write(compose(open(p, encoding="utf-8").read()))
    print("wrote", os.path.relpath(out, ROOT))
