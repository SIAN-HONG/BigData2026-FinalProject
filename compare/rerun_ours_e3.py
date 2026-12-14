"""Re-run E3 (names) for our transcoder on ML-1M from the teammate's context file, writing to compare/out_e3_tc.
usage (from the repo root): python compare/rerun_ours_e3.py"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from evals import naming  # noqa: E402

naming.OUT = REPO / "compare" / "out_e3_tc"
sys.argv = ["naming", "ml1m", "--dict", "tc"]
naming.main()
