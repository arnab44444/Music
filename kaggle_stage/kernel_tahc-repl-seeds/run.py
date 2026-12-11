# Kaggle kernel: faithful replication of the base paper (RQ5), LSTM seeds 1-2, Transformer seed 1 (Transformer seed 2 runs elsewhere)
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
