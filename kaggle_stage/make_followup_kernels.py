"""Follow-up Kaggle kernels: large (59M) seed-1 runs and base-paper replication seeds 1-2.

The current code (src/ + scripts/) is embedded in each run.py as a base64 zip, so the kernels do
not depend on the (older) code.zip inside the tahc-music-data dataset.
"""
import base64
import io
import json
import zipfile
from pathlib import Path

D = Path(__file__).parent
ROOT = Path("E:/music/tahc")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list((ROOT / "src" / "tahc").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        z.write(p, p.relative_to(ROOT).as_posix())
CODE_B64 = base64.b64encode(buf.getvalue()).decode()

LARGE = ["--d_model", "640", "--n_layers", "12", "--n_heads", "10", "--batch", "8", "--accum", "2"]  # as local s0

TPL = '''# Kaggle kernel: __TITLE__
# train -> test NLL; generation evaluation is done locally (same decoding protocol for all models).
import base64, glob, io, json, os, shutil, subprocess, sys, zipfile
JOBS = __JOBS__
W = "/kaggle/working"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "symusic==0.6.0"], check=False)
subprocess.run(["nvidia-smi"], check=False)
zipfile.ZipFile(io.BytesIO(base64.b64decode("__CODE__"))).extractall(f"{W}/code")
assert os.path.exists(f"{W}/code/scripts/train.py")
meta = glob.glob("/kaggle/input/**/meta.json", recursive=True)
data_dir = os.path.dirname(meta[0])
print("data_dir", data_dir, sorted(os.listdir(data_dir)), flush=True)
env = dict(os.environ, PYTHONPATH=f"{W}/code/src")
runs, nll = f"{W}/runs", f"{W}/outputs/nll"


def sh(args):
    print(">>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=f"{W}/code", env=env)
    print("exit", r.returncode, flush=True)
    return r.returncode


for arch, variant, seed, extra in JOBS:
    name = f"{arch}_{variant}_s{seed}"
    rc = sh(["scripts/train.py", "--arch", arch, "--variant", variant, "--seed", str(seed), "--steps", "20000",
             "--data", data_dir, "--out", runs] + extra)
    if rc != 0 or not os.path.exists(f"{runs}/{name}/done.json"):
        print("TRAINING FAILED", name, flush=True)
        continue
    dst = f"{W}/outputs/runs/{name}"
    os.makedirs(dst, exist_ok=True)
    for f in ["config.json", "log.jsonl", "done.json", "best.pt"]:
        shutil.copy(f"{runs}/{name}/{f}", f"{dst}/{f}")
    sh(["scripts/eval_nll.py", "--run", name, "--runs_dir", runs, "--data", data_dir, "--out", nll])
    shutil.rmtree(f"{runs}/{name}", ignore_errors=True)
print("ALL DONE", flush=True)
'''

REPL = '''# Kaggle kernel: faithful replication of the base paper (RQ5), LSTM seeds 1-2, Transformer seed 1 (Transformer seed 2 runs elsewhere)
import glob, os, shutil, subprocess, sys
subprocess.run(["nvidia-smi"], check=False)
src = glob.glob("/kaggle/input/**/replicate_base.py", recursive=True)[0]
data = glob.glob("/kaggle/input/**/base_tokens.pkl", recursive=True)[0]
shutil.copy(src, "/kaggle/working/replicate_base.py")
for arch, seed in [("lstm", 1), ("transformer", 1), ("lstm", 2)]:  # fits the remaining joytu4 quota (~2.5 h)
    if True:
        r = subprocess.run([sys.executable, "/kaggle/working/replicate_base.py", "--data", data, "--arch", arch,
                            "--seed", str(seed), "--out", f"/kaggle/working/outputs/{arch}_s{seed}"])
        print("exit", arch, seed, r.returncode, flush=True)
'''


def meta(slug, ds, internet):
    return {"id": f"joytu4/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": internet,
            "dataset_sources": [ds], "competition_sources": [], "kernel_sources": []}


for v in ["section", "lookahead", "static"]:
    slug = f"tahc-large-{v}-s1"
    k = D / f"kernel_{slug}"
    k.mkdir(exist_ok=True)
    jobs = [["transformer", v, 1, LARGE]]
    (k / "run.py").write_text(TPL.replace("__TITLE__", f"large Transformer (59M), {v}, seed 1")
                              .replace("__JOBS__", json.dumps(jobs)).replace("__CODE__", CODE_B64), encoding="utf-8")
    json.dump(meta(slug, "joytu4/tahc-music-data", True), open(k / "kernel-metadata.json", "w"), indent=2)
    print(slug)
# second account (arnabbiswas4444): large static seed 1 (moved here) and large seed 2 for all variants
for v, s in [("static", 1), ("section", 2), ("lookahead", 2), ("section", 1), ("lookahead", 1), ("static", 2)]:
    slug = f"tahc-large-{v}-s{s}"
    k = D / f"kernel_arnab_{slug}"
    k.mkdir(exist_ok=True)
    jobs = [["transformer", v, s, LARGE]]
    (k / "run.py").write_text(TPL.replace("__TITLE__", f"large Transformer (59M), {v}, seed {s}")
                              .replace("__JOBS__", json.dumps(jobs)).replace("__CODE__", CODE_B64), encoding="utf-8")
    m = meta(slug, "arnabbiswas4444/tahc-music-data", True)
    m["id"] = f"arnabbiswas4444/{slug}"
    json.dump(m, open(k / "kernel-metadata.json", "w"), indent=2)
    print("arnab", slug)
slug = "tahc-repl-seeds"
k = D / f"kernel_{slug}"
k.mkdir(exist_ok=True)
(k / "run.py").write_text(REPL, encoding="utf-8")
json.dump(meta(slug, "joytu4/tahc-replication-data", False), open(k / "kernel-metadata.json", "w"), indent=2)
print(slug)
