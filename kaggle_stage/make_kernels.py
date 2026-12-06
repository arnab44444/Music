import json
from pathlib import Path

D = Path(__file__).parent
TPL = (D / "kernel_jobs_template.py").read_text(encoding="utf-8")
SMALL = ["--d_model", "256", "--n_layers", "4", "--n_heads", "4"]
SMALL_LSTM = ["--d_model", "256", "--lstm_hidden", "366", "--lstm_layers", "3"]  # 3.24 M, matched
MEDIUM = ["--d_model", "384", "--n_layers", "6", "--n_heads", "6"]               # 10.77 M

KERNELS = {
    "tahc-small-ablation": ("small btc ablation + parameter-matched small LSTM",
                            [["transformer", "btc", s, SMALL] for s in range(3)] +
                            [["lstm", "static", s, SMALL_LSTM] for s in range(3)]),
    "tahc-medium-s0": ("medium Transformer (10.8M), seed 0",
                       [["transformer", v, 0, MEDIUM] for v in ["static", "section", "lookahead"]]),
    "tahc-medium-s1": ("medium Transformer (10.8M), seed 1",
                       [["transformer", v, 1, MEDIUM] for v in ["static", "section", "lookahead"]]),
    "tahc-medium-aux": ("medium Transformer (10.8M), lookahead + auxiliary transition loss (lambda=0.1), seeds 0-1",
                        [["transformer", "lookahead", s, MEDIUM + ["--aux_weight", "0.1"]] for s in range(2)]),
    "tahc-medium-s2": ("medium Transformer (10.8M), seed 2",
                       [["transformer", v, 2, MEDIUM] for v in ["static", "section", "lookahead"]]),
    "tahc-small-aux": ("small Transformer (3.2M), lookahead + auxiliary transition loss (lambda=0.1), seeds 0-2",
                       [["transformer", "lookahead", s, SMALL + ["--aux_weight", "0.1"]] for s in range(3)]),
}
for slug, (title, jobs) in KERNELS.items():
    k = D / f"kernel_{slug}"
    k.mkdir(exist_ok=True)
    (k / "run.py").write_text(TPL.replace("__TITLE__", title).replace("__JOBS__", json.dumps(jobs)), encoding="utf-8")
    json.dump({"id": f"joytu4/{slug}", "title": slug, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": ["joytu4/tahc-music-data"], "competition_sources": [], "kernel_sources": []},
              open(k / "kernel-metadata.json", "w"), indent=2)
    print(slug, len(jobs), "jobs")
