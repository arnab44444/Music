import json
from pathlib import Path

D = Path(__file__).parent
TPL = '''# Kaggle kernel: faithful replication of the base paper (RQ5), arch = __ARCH__, seed 0
import glob, os, shutil, subprocess, sys
subprocess.run(["nvidia-smi"], check=False)
src = glob.glob("/kaggle/input/**/replicate_base.py", recursive=True)[0]
data = glob.glob("/kaggle/input/**/base_tokens.pkl", recursive=True)[0]
shutil.copy(src, "/kaggle/working/replicate_base.py")
r = subprocess.run([sys.executable, "/kaggle/working/replicate_base.py", "--data", data, "--arch", "__ARCH__",
                    "--seed", "0", "--out", "/kaggle/working/outputs/__ARCH___s0"])
print("exit", r.returncode, flush=True)
'''
for arch, slug in [("lstm", "tahc-repl-lstm"), ("transformer", "tahc-repl-tf")]:
    k = D / f"kernel_{slug}"
    k.mkdir(exist_ok=True)
    (k / "run.py").write_text(TPL.replace("__ARCH__", arch), encoding="utf-8")
    json.dump({"id": f"joytu4/{slug}", "title": slug, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": False,
               "dataset_sources": ["joytu4/tahc-replication-data"], "competition_sources": [], "kernel_sources": []},
              open(k / "kernel-metadata.json", "w"), indent=2)
    print(slug)
