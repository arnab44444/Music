"""Run a list of training (+ evaluation) jobs sequentially; skip finished ones."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd, log):
    print(">>", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    print("   exit", r.returncode, flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="comma list arch:variant:seed")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--extra", default="")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    logs = ROOT / "outputs" / "logs"; logs.mkdir(parents=True, exist_ok=True)
    for job in a.jobs.split(","):
        parts = job.split(":")  # arch:variant:seed[:aux|:cfg]
        arch, variant, seed = parts[:3]
        use_aux = len(parts) > 3 and parts[3] == "aux"
        use_cfg = len(parts) > 3 and parts[3] == "cfg"
        name = f"{arch}_{variant}{'aux' if use_aux else ''}{'cfg' if use_cfg else ''}_s{seed}"
        rd = ROOT / "outputs" / "runs" / name
        if not (rd / "done.json").exists():
            cmd = [PY, "scripts/train.py", "--arch", arch, "--variant", variant, "--seed", seed,
                   "--steps", str(a.steps)] + (a.extra.split() if a.extra else [])
            if arch == "lstm":  # parameter-matched to the Transformer (25.37 M vs 25.38 M)
                cmd += ["--lstm_hidden", "1060", "--lstm_layers", "3"]
            if use_aux:  # auxiliary transition loss, weight fixed a priori (not tuned)
                cmd += ["--aux_weight", "0.1"]
            if use_cfg:  # control dropout for classifier-free guidance, rate fixed a priori (not tuned)
                cmd += ["--cond_drop", "0.1"]
            run(cmd, logs / f"{name}.log")
        if a.eval and (rd / "done.json").exists():  # never evaluate a crashed (unfinished) run
            if not (ROOT / "outputs" / "nll" / f"{name}.json").exists():
                run([PY, "scripts/eval_nll.py", "--run", name], logs / f"{name}_nll.log")
            if not (ROOT / "outputs" / "eval" / name / "pieces.csv").exists():
                run([PY, "scripts/run_eval.py", "--run", name], logs / f"{name}_eval.log")


if __name__ == "__main__":
    main()
