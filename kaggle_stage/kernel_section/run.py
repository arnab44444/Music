# Kaggle kernel: model-scale robustness study (small Transformer), variant = section
# Runs seeds 0..2 sequentially: train -> test NLL -> generation evaluation. Each finished
# run is copied to /kaggle/working/outputs so partial results survive a quota stop.
import glob
import os
import shutil
import subprocess
import sys
import zipfile

VARIANT = "section"
SEEDS = [0, 1, 2]
W = "/kaggle/working"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "symusic==0.6.0"], check=False)
subprocess.run(["nvidia-smi"], check=False)

# Kaggle auto-extracts zip files inside datasets, so look for the extracted code first.
model_py = glob.glob("/kaggle/input/**/src/tahc/model.py", recursive=True)
if model_py:
    code_root = os.path.dirname(os.path.dirname(os.path.dirname(model_py[0])))
    shutil.copytree(code_root, f"{W}/code", dirs_exist_ok=True)
else:
    code_zip = glob.glob("/kaggle/input/**/code.zip", recursive=True)
    assert code_zip, "code not found under /kaggle/input: " + str(glob.glob("/kaggle/input/**", recursive=True)[:50])
    zipfile.ZipFile(code_zip[0]).extractall(f"{W}/code")
assert os.path.exists(f"{W}/code/scripts/train.py"), os.listdir(f"{W}/code")
meta = glob.glob("/kaggle/input/**/meta.json", recursive=True)
if meta:
    data_dir = os.path.dirname(meta[0])
else:  # dataset delivered as a zip archive
    dz = glob.glob("/kaggle/input/**/dataset.zip", recursive=True)[0]
    zipfile.ZipFile(dz).extractall(f"{W}/data")
    data_dir = os.path.dirname(glob.glob(f"{W}/data/**/meta.json", recursive=True)[0])
print("data_dir", data_dir, os.listdir(data_dir), flush=True)

env = dict(os.environ, PYTHONPATH=f"{W}/code/src")
runs, evals, nll = f"{W}/runs", f"{W}/outputs/eval", f"{W}/outputs/nll"


def sh(args):
    print(">>", " ".join(args), flush=True)
    r = subprocess.run([sys.executable] + args, cwd=f"{W}/code", env=env)
    print("exit", r.returncode, flush=True)
    return r.returncode


for seed in SEEDS:
    name = f"transformer_{VARIANT}_s{seed}"
    rc = sh(["scripts/train.py", "--variant", VARIANT, "--seed", str(seed), "--steps", "20000",
             "--d_model", "256", "--n_layers", "4", "--n_heads", "4", "--data", data_dir, "--out", runs])
    if rc != 0:
        continue
    os.makedirs(f"{W}/outputs/runs/{name}", exist_ok=True)
    for f in ["config.json", "log.jsonl", "done.json", "best.pt"]:
        if os.path.exists(f"{runs}/{name}/{f}"):
            shutil.copy(f"{runs}/{name}/{f}", f"{W}/outputs/runs/{name}/{f}")
    sh(["scripts/eval_nll.py", "--run", name, "--runs_dir", runs, "--data", data_dir, "--out", nll])
    sh(["scripts/run_eval.py", "--run", name, "--runs_dir", runs, "--data", data_dir, "--out", evals])
    for p in glob.glob(f"{evals}/{name}/gen.pkl"):
        os.remove(p)  # keep outputs small; metrics CSVs + MIDI samples are kept
shutil.rmtree(runs, ignore_errors=True)
print("ALL DONE", flush=True)

