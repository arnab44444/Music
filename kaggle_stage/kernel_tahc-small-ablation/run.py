# Kaggle kernel: small btc ablation + parameter-matched small LSTM
# Jobs run sequentially: train -> test NLL. Generation evaluation is done locally for all
# Kaggle models (identical decoding protocol and hardware). Each finished run is copied to
# /kaggle/working/outputs immediately so partial results survive a quota/time stop.
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

JOBS = [["transformer", "btc", 0, ["--d_model", "256", "--n_layers", "4", "--n_heads", "4"]], ["transformer", "btc", 1, ["--d_model", "256", "--n_layers", "4", "--n_heads", "4"]], ["transformer", "btc", 2, ["--d_model", "256", "--n_layers", "4", "--n_heads", "4"]], ["lstm", "static", 0, ["--d_model", "256", "--lstm_hidden", "366", "--lstm_layers", "3"]], ["lstm", "static", 1, ["--d_model", "256", "--lstm_hidden", "366", "--lstm_layers", "3"]], ["lstm", "static", 2, ["--d_model", "256", "--lstm_hidden", "366", "--lstm_layers", "3"]]]   # list of [arch, variant, seed, [extra train args]]
W = "/kaggle/working"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "symusic==0.6.0"], check=False)
subprocess.run(["nvidia-smi"], check=False)

# Kaggle auto-extracts zip files inside datasets, so look for the extracted code first.
model_py = glob.glob("/kaggle/input/**/src/tahc/model.py", recursive=True)
if model_py:
    code_root = os.path.dirname(os.path.dirname(os.path.dirname(model_py[0])))
    shutil.copytree(code_root, f"{W}/code", dirs_exist_ok=True)
else:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/code.zip", recursive=True)[0]).extractall(f"{W}/code")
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
    name = f"{arch}_{variant}{'aux' if '--aux_weight' in extra else ''}_s{seed}"  # matches train.py naming
    rc = sh(["scripts/train.py", "--arch", arch, "--variant", variant, "--seed", str(seed), "--steps", "20000",
             "--data", data_dir, "--out", runs] + extra)
    if rc != 0:
        continue
    dst = f"{W}/outputs/runs/{name}"
    os.makedirs(dst, exist_ok=True)
    for f in ["config.json", "log.jsonl", "done.json", "best.pt"]:
        if os.path.exists(f"{runs}/{name}/{f}"):
            shutil.copy(f"{runs}/{name}/{f}", f"{dst}/{f}")
    sh(["scripts/eval_nll.py", "--run", name, "--runs_dir", runs, "--data", data_dir, "--out", nll])
    shutil.rmtree(f"{runs}/{name}", ignore_errors=True)  # keep working dir small
print("ALL DONE", flush=True)
