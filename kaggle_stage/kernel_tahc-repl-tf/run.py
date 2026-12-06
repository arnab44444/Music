# Kaggle kernel: faithful replication of the base paper (RQ5), arch = transformer, seed 0
import glob, os, shutil, subprocess, sys
subprocess.run(["nvidia-smi"], check=False)
src = glob.glob("/kaggle/input/**/replicate_base.py", recursive=True)[0]
data = glob.glob("/kaggle/input/**/base_tokens.pkl", recursive=True)[0]
shutil.copy(src, "/kaggle/working/replicate_base.py")
r = subprocess.run([sys.executable, "/kaggle/working/replicate_base.py", "--data", data, "--arch", "transformer",
                    "--seed", "0", "--out", "/kaggle/working/outputs/transformer_s0"])
print("exit", r.returncode, flush=True)
