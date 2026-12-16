"""Revision R6 (docs/research_design.md, 2026-12-13): extra seeds 3 and 4 for C1 `section` and C2 `lookahead`
on the third Kaggle account (soumyamallikarka). One dataset, two kernels (one per seed, so both can run at once):
  tahc-seed3: section s3, lookahead s3      tahc-seed4: section s4, lookahead s4
Each job: train (25M Transformer, 20k steps) -> test NLL. Generation evaluation is done locally.
Unlike make_revision_kernels.py, pieces_test.pkl is included, so the NLL step can run on Kaggle.
"""
import base64, io, json, shutil, zipfile
from pathlib import Path

USER = "soumyamallikarka"
ROOT = Path("E:/music/tahc")
DATA = Path("E:/music/data/dataset")
STAGE = Path("C:/tahc_work/kaggle")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list((ROOT / "src" / "tahc").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        z.write(p, p.relative_to(ROOT).as_posix())
CODE_B64 = base64.b64encode(buf.getvalue()).decode()
TPL = (Path(__file__).parent / "make_followup_kernels.py").read_text(encoding="utf-8")
TPL = TPL[TPL.index("TPL = '''") + 9:]
TPL = TPL[:TPL.index("'''")]

ds = STAGE / f"ds_{USER}"
if ds.exists():
    shutil.rmtree(ds)
ds.mkdir(parents=True)
files = ["meta.json", "bins.json", "bin_centres.json", "pieces_test.pkl"] + \
        [f"tok_{v}_{s}.npz" for v in ("section", "lookahead") for s in ("train", "valid", "test")]
for f in files:
    shutil.copy(DATA / f, ds / f)
json.dump({"title": "tahc-seed34-data", "id": f"{USER}/tahc-seed34-data", "licenses": [{"name": "CC-BY-4.0"}]},
          open(ds / "dataset-metadata.json", "w"), indent=2)

for seed in (3, 4):
    slug = f"tahc-seed{seed}"
    kd = STAGE / f"kernel_{USER}_{slug}"
    if kd.exists():
        shutil.rmtree(kd)
    kd.mkdir(parents=True)
    jobs = [["transformer", v, seed, []] for v in ("section", "lookahead")]
    run = TPL.replace("__TITLE__", slug).replace("__JOBS__", json.dumps(jobs)).replace("__CODE__", CODE_B64)
    (kd / "run.py").write_text(run, encoding="utf-8")
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{USER}/tahc-seed34-data"], "competition_sources": [], "kernel_sources": []},
              open(kd / "kernel-metadata.json", "w"), indent=2)
    print("staged", slug, jobs)
print("dataset", ds, sorted(p.name for p in ds.iterdir()))
