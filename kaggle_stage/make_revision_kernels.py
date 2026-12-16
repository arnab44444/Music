"""Revision kernels (docs/research_design.md, 2026-12-13): gate-width variants gated1 / gated4, 3 seeds each.

One private dataset + one kernel per Kaggle account (each account has its own GPU quota):
  joytu4          -> gated1 (seeds 0-2)
  arnabbiswas4444 -> gated4 (seeds 0-2)
The current code (src/ + scripts/) is embedded in run.py as a base64 zip. Staging lives on C: (E: is full).
"""
import base64, io, json, shutil, zipfile
from pathlib import Path

ROOT = Path("E:/music/tahc")
TOK = Path("C:/tahc_work/dataset")
STAGE = Path("C:/tahc_work/kaggle")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list((ROOT / "src" / "tahc").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        z.write(p, p.relative_to(ROOT).as_posix())
CODE_B64 = base64.b64encode(buf.getvalue()).decode()
TPL = (Path(__file__).parent / "make_followup_kernels.py").read_text(encoding="utf-8")
TPL = TPL[TPL.index("TPL = '''") + 9:]
TPL = TPL[:TPL.index("'''")]

for user, variant in [("joytu4", "gated1"), ("arnabbiswas4444", "gated4")]:
    slug = f"tahc-rev-{variant}"
    ds = STAGE / f"ds_{user}"
    if ds.exists():
        shutil.rmtree(ds)
    ds.mkdir(parents=True)
    for f in ["meta.json", "bins.json", "bin_centres.json"] + [f"tok_{variant}_{s}.npz" for s in ("train", "valid", "test")]:
        shutil.copy(TOK / f, ds / f)
    json.dump({"title": f"tahc-rev-data-{variant}", "id": f"{user}/tahc-rev-data-{variant}",
               "licenses": [{"name": "CC-BY-4.0"}]}, open(ds / "dataset-metadata.json", "w"), indent=2)
    kd = STAGE / f"kernel_{user}_{slug}"
    if kd.exists():
        shutil.rmtree(kd)
    kd.mkdir(parents=True)
    jobs = [["transformer", variant, s, []] for s in (0, 1, 2)]
    run = TPL.replace("__TITLE__", slug).replace("__JOBS__", json.dumps(jobs)).replace("__CODE__", CODE_B64)
    (kd / "run.py").write_text(run, encoding="utf-8")
    json.dump({"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": [f"{user}/tahc-rev-data-{variant}"], "competition_sources": [], "kernel_sources": []},
              open(kd / "kernel-metadata.json", "w"), indent=2)
    print("staged", user, variant, ds, kd)
