"""Run the full experiment (or a range of stages) for one config.

    python scripts/run_pipeline.py --config configs/default.yaml
    python scripts/run_pipeline.py --config configs/default.yaml --from 3   # re-run analysis only

Stages: 1 prepare data | 2 inference + extraction | 3 ID estimation | 4 statistics | 5 figures
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = {1: "01_prepare_data.py", 2: "02_run_inference.py", 3: "03_estimate_id.py",
          4: "04_analyze.py", 5: "05_plot.py"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--from", dest="start", type=int, default=1)
ap.add_argument("--to", dest="end", type=int, default=5)
args = ap.parse_args()

for k in range(args.start, args.end + 1):
    t0 = time.time()
    print(f"=== stage {k}: {STAGES[k]} ===", flush=True)
    subprocess.run([sys.executable, str(HERE / STAGES[k]), "--config", args.config], check=True)
    print(f"=== stage {k} done in {(time.time() - t0) / 60:.1f} min ===", flush=True)
