"""Revision R7 (docs/research_design.md, 2026-12-13): hardware replicate on Kaggle T4 (account djfox007).
Seed 0 of section, lookahead, gated retrained with the identical command; generation evaluation is done locally.
  tahc-hw-a: section s0, lookahead s0      tahc-hw-b: gated s0
"""
import base64, io, json, shutil, zipfile
from pathlib import Path

USER = "djfox007"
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
        [f"tok_{v}_{s}.npz" for v in ("section", "lookahead", "gated") for s in ("train", "valid", "test")]
for f in files:
    shutil.copy(DATA / f, ds / f)
json.dump({"title": "tahc-hwrep-data", "id": f"{USER}/tahc-hwrep-data", "licenses": [{"name": "CC-BY-4.0"}]},
          open(ds / "dataset-metadata.json", "w"), indent=2)

for slug, jobs in [("tahc-hw-a", [["transformer", "section", 0, []], ["transformer", "lookahead", 0, []]]), ("tahc-hw-b", [["transformer", "gated", 0, []]])]:

    kd = STAGE / f"kernel_{USER}_{slug}"
    if kd.exists():
        shutil.rmtree(kd)
    kd.mkdir(parents=True)

    run = TPL.replace("__TITLE__", slug).replace("__JOBS__", json.dumps(jobs)).replace("__CODE__", CODE_B64)
    (kd / "run.py").write_text(run, encoding="utf-8")
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{USER}/tahc-hwrep-data"], "competition_sources": [], "kernel_sources": []},
              open(kd / "kernel-metadata.json", "w"), indent=2)
    print("staged", slug, jobs)
print("dataset", ds, sorted(p.name for p in ds.iterdir()))
