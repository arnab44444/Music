"""Generation-evaluate every downloaded Kaggle checkpoint that has not been evaluated yet.

Kaggle outputs live in outputs/kaggle_<scale>/<kernel>/outputs/runs/<run>/; evaluations go to
outputs/eval_<scale>/<run>/ (same protocol and hardware as the local models).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main():
    for scale_dir in sorted(OUT.glob("kaggle_*")):
        scale = scale_dir.name.split("_", 1)[1]
        for run in sorted(scale_dir.glob("*/outputs/runs/*")):
            if not (run / "best.pt").exists() or not (run / "done.json").exists():
                continue
            # test NLL: use the Kaggle result if the kernel produced one, otherwise compute it here
            # (the second-account dataset lacked pieces_test.pkl, so its kernels' NLL step failed)
            kaggle_nll = run.parent.parent / "nll" / f"{run.name}.json"
            local_nll = OUT / f"nll_{scale}" / f"{run.name}.json"
            if not kaggle_nll.exists() and not local_nll.exists():
                print(f">> nll {scale}/{run.name}", flush=True)
                with open(OUT / "logs" / f"{scale}_{run.name}_nll.log", "w") as f:
                    r = subprocess.run([sys.executable, "scripts/eval_nll.py", "--run", run.name,
                                        "--runs_dir", str(run.parent), "--out", str(OUT / f"nll_{scale}")],
                                       cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
                print("   exit", r.returncode, flush=True)
            dst = OUT / f"eval_{scale}" / run.name
            if (dst / "pieces.csv").exists():
                continue
            print(f">> eval {scale}/{run.name}", flush=True)
            log = OUT / "logs" / f"{scale}_{run.name}_eval.log"
            with open(log, "w") as f:
                r = subprocess.run([sys.executable, "scripts/run_eval.py", "--run", run.name,
                                    "--runs_dir", str(run.parent), "--out", str(OUT / f"eval_{scale}")],
                                   cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            print("   exit", r.returncode, flush=True)


if __name__ == "__main__":
    main()
