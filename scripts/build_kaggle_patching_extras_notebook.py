"""Build one Kaggle notebook per model for the five patching checks of ledger §150:
``python scripts/build_kaggle_patching_extras_notebook.py --model gpt2|codi1b|simcot|codi3b|codi8b|all``.
Writes ``kernel-metadata.json`` beside the notebook for ``kaggle kernels push``."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    import nbformat as nbf
except ModuleNotFoundError:
    from scripts.notebook_compat import nbf

from scripts.build_kaggle_latent_monitor_audit_notebook import MODELS  # noqa: E402  (configs, precisions, gate kind, batch sizes)

RUN_COMMIT = "ce0acc457c7a57845c680995e2a65de0fa3399d8"   # pinned after the tests pass (see tests/test_patching_extras_notebook.py)
ROUTES_RUN_COMMIT = "0000000000000000000000000000000000000000"   # the §151 notebooks (variant "routes"); pinned after the tests pass
KAGGLE_USER = "jonraza15"
POOL = "gsm8k_test"
TESTS = ["tests/test_official_codi_family.py", "tests/test_cache_carrier.py", "tests/test_directed_counterfactual_runner.py",
         "tests/test_masking_audit_runner.py", "tests/test_patching_extras.py", "tests/test_patching_extras_runner.py"]


def title(model: str, variant: str = "extras") -> str:
    return ("Patching extras " if variant == "extras" else "Prompt route ") + MODELS[model]['title']


def slug(model: str, variant: str = "extras") -> str:
    return re.sub(r"[^a-z0-9]+", "-", title(model, variant).lower()).strip("-")


def card_pairs_sha(model: str) -> str | None:
    """The model's filed card fingerprint of its long-profile pair file (ledger §123/§134), for the in-run comparison."""
    path = ROOT / "docs" / "latent_monitor_audit" / f"{model}_{POOL}.card.json"
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("fingerprints", {}).get("twins_long", {}).get("pairs")


def build(model: str, variant: str = "extras") -> Path:
    """``variant`` ``extras``: the five checks of §150.  ``routes``: §151, the prompt hidden from the answer and the prompt-only probes."""
    spec = MODELS[model]
    routes = variant == "routes"
    commit = ROUTES_RUN_COMMIT if routes else RUN_COMMIT
    stages = ["prompt_probe", "restricted"] if routes else ["pairs", "ablation"]
    out_dir = ROOT / "notebooks" / "kaggle_patching_extras" / (model + ("_routes" if routes else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []
    md = lambda v: cells.append(nbf.v4.new_markdown_cell(v.strip()))
    code = lambda v: cells.append(nbf.v4.new_code_cell(v.strip()))
    md(f"""
# {'Closing the prompt route, and prompt-only probes' if routes else 'Five checks on the patching results'}: {spec['title']} on `{POOL}` (ledger {'§151' if routes else '§150'})

## tl;dr

**No training.** On the gated long counterfactual pairs: the logit difference beside the interchange
success rate, keys against values (all layers and by quarter of the depth), multi-site patches and
reader-specific patches. On the first 512 rows of the pool: mean ablation, attention knockout and a
resampling ablation side by side. Writes `summary.json` and `summary.md`.
{"Attach `dannyism11/tsv-ccc` (the official GPT-2 reproduction) for the gate." if spec['datasets'] else "No dataset to attach; the gate is the full GSM8K reproduction."}
""")
    md("## Setup")
    code(f'''
REPO_URL = "https://github.com/0x0shephard/latent-reasoning.git"
RUN_COMMIT = "{commit}"
REPO_DIR = "/kaggle/working/latent-reasoning"
CONFIG = "{spec['config']}"
MODEL = "{model}"
POOL = "{POOL}"
OUTPUT_ROOT = "/kaggle/working/patching_{variant}_{model}"
STAGES = {stages!r}
EXPECTED_PAIRS_SHA256 = {card_pairs_sha(model)!r}
RUN_SMOKE = True
BATCH_SIZE = "{spec.get("batch_size", "32")}"
PRECISIONS = {json.dumps(spec.get("precisions", ["float16", "float32"]))}
import torch
if MODEL == "codi8b":
    assert torch.cuda.device_count() >= 2, "the 8B model needs both T4s (accelerator GPU T4 x2)"

import glob, json, os, pathlib, subprocess, sys, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
assert len(RUN_COMMIT) == 40 and RUN_COMMIT != "0" * 40
if not pathlib.Path(REPO_DIR).exists():
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
subprocess.run(["git", "-C", REPO_DIR, "fetch", "--all", "--tags"], check=True)
subprocess.run(["git", "-C", REPO_DIR, "checkout", RUN_COMMIT], check=True)
os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)
print("code commit", subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip())
print("gpu", subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
''')
    md("### Environment and focused tests")
    code(f'''
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "tpot"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.52.4", "datasets==3.6.0", "peft==0.15.2", "accelerate==1.7.0",
                "huggingface-hub>=0.34,<1.0", "safetensors==0.5.3", "pytest>=8,<10"], check=True)
probe = subprocess.run([sys.executable, "-c",
    "from peft.import_utils import is_torchao_available\\ntry:\\n print(is_torchao_available())\\nexcept ImportError:\\n print('incompatible')"],
    capture_output=True, text=True)
if "incompatible" in probe.stdout:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", *{json.dumps(TESTS)}], check=True)

def run_with_retry(command, attempts=3, wait=60):
    for attempt in range(1, attempts + 1):
        result = subprocess.run(command)
        if result.returncode == 0:
            return
        if attempt == attempts:
            raise subprocess.CalledProcessError(result.returncode, command)
        print(f"runner exited with {{result.returncode}}; retrying in {{wait}}s ({{attempt + 1}}/{{attempts}})")
        time.sleep(wait)
''')
    md("## Step 1: gate")
    if spec["gate"] == "dataset":
        code(r'''
found = sorted(glob.glob("/kaggle/input/**/official_codi_gpt2/eval/revision_fd641b3d/full_gsm8k/summary.json", recursive=True), key=len)
assert found, "Attach the completed official GPT-2 CODI reproduction dataset (dannyism11/tsv-ccc)"
REPRODUCTION_SUMMARY = found[0]; PRECISION = "float32"
print("reproduction", REPRODUCTION_SUMMARY)
''')
    else:
        code(r'''
def summary_under(root):
    found = sorted(glob.glob(f"{root}/eval/revision_*/full_*/summary.json"), key=os.path.getmtime)
    return found[-1] if found else None

import yaml
cfg = yaml.safe_load(open(CONFIG)); PAPER = cfg["accuracy_gate"]["published_accuracy"]["gsm8k"]
PRECISION = None
for precision in PRECISIONS:
    run_with_retry([sys.executable, "-u", "-m", "src.eval.official_codi", "--config", CONFIG, "--device", "cuda",
                    "--set", f"model.dtype={precision}", "--set", f"eval.batch_size={BATCH_SIZE}"])
    REPRODUCTION_SUMMARY = summary_under(cfg["output_dir"])
    gate = json.loads(open(REPRODUCTION_SUMMARY).read())
    acc = gate["datasets"]["gsm8k"]
    print(f"{precision}: gsm8k {acc:.4f} (paper {PAPER}, delta {acc - PAPER:+.4f}); gate {gate['accuracy_gate']['status']}")
    if gate["accuracy_gate"]["status"] == "passed":
        PRECISION = precision
        break
assert PRECISION, "gate failed in both precisions"
''')
    md("## Step 2: the five checks (smoke first, then full)")
    code(r'''
def extras(out, smoke):
    cmd = [sys.executable, "-u", "scripts/run_codi_patching_extras.py", "--config", CONFIG, "--pool", POOL,
           "--reproduction-summary", REPRODUCTION_SUMMARY, "--output-dir", out, "--batch-size", BATCH_SIZE,
           "--precision", PRECISION, "--device", "cuda", "--model-name", MODEL, "--stages", *STAGES]
    if EXPECTED_PAIRS_SHA256:
        cmd += ["--expected-pairs-sha256", EXPECTED_PAIRS_SHA256]
    if smoke:
        cmd.append("--smoke")
    run_with_retry(cmd)
    return json.loads(open(pathlib.Path(out) / "summary.json").read())

if RUN_SMOKE:
    extras(OUTPUT_ROOT + "_smoke", True)
summary = extras(OUTPUT_ROOT, False)
''')
    md("## Results")
    code(r'''
from IPython.display import Markdown, display
display(Markdown(open(pathlib.Path(OUTPUT_ROOT) / "summary.md").read()))
print("pair file matches the card:", summary.get("pairs_header", summary.get("pairs_stage", {})).get("pairs_match_card"))
for stage in ("pairs_stage", "ablation_stage", "prompt_probe_stage", "restricted_stage"):
    if stage in summary and "checks" in summary[stage]:
        print(stage, json.dumps(summary[stage]["checks"], indent=2))
''')
    md("## Keep the output under Kaggle's 500-file cap")
    code(r'''
import shutil
shutil.rmtree(REPO_DIR, ignore_errors=True)   # the clone (with .git) is not an output
print("removed", REPO_DIR, "; remaining output files:", sum(len(f) for _, _, f in os.walk("/kaggle/working")))
''')
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python", "version": "3"}, "kaggle": {"accelerator": "gpu", "internet": True}}
    name = f"kaggle_patching_{variant}_{model}.ipynb"
    nbf.write(nb, out_dir / name)
    (out_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{KAGGLE_USER}/{slug(model, variant)}", "title": title(model, variant), "code_file": name,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": spec["datasets"], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=2) + "\n")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS) + ["all"], default="all")
    parser.add_argument("--variant", choices=("extras", "routes"), default="extras")
    args = parser.parse_args()
    for model in (sorted(MODELS) if args.model == "all" else [args.model]):
        print(build(model, args.variant))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
