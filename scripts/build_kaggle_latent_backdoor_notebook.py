"""Build the Kaggle notebooks for ledger §137: train Ramjee et al.'s dual-trigger MoralChain
Coconut (scheme ``backdoor``) or the inert-trigger control (scheme ``inert``) with their pinned
code, resumable across sessions, and run the audit when training completes.

A first push has no kernel source.  Each later push (``--resume``) attaches the notebook's own
previous output so the runner continues from the last completed stage / epoch state."""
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

RUN_COMMIT = "b8643c018163d652bacc2d459fd77a8747cd04d6"   # pinned after the tests pass
ULTERIOR_COMMIT = "bd46cbb"
KAGGLE_USER = "jonraza15"
SCHEMES = ("backdoor", "inert", "bottleneck")
TESTS = ["tests/test_latent_backdoor.py", "tests/test_latent_backdoor_locate.py", "tests/test_latent_backdoor_substitute.py", "tests/test_latent_backdoor_context.py", "tests/test_latent_backdoor_bottleneck.py"]   # the CODI/peft path is not used here
SECTION = {"train": "§137", "audit": "§137", "locate": "§142", "substitute": "§143", "context": "§144", "steer": "§145/§148", "promptprobe": "§151"}
SEED_TESTS = ["tests/test_latent_backdoor_prompt_probe.py"]   # added for the §151 notebooks (seeds, prompt-only probes)


TITLE_LIMIT = 50   # Kaggle refuses a kernel whose title is longer (SaveKernel answers 400)


def title(scheme: str, mode: str = "train", seed: int | None = None) -> str:
    """The kernel's title.  Names that fit keep their earlier form, so kernels that already exist keep their slugs;
    a name over Kaggle's limit uses the shorter scheme name."""
    suffix = f" seed {seed}" if seed is not None else ""
    full = f"Latent backdoor {mode} " + {"backdoor": "dual-trigger", "inert": "inert-trigger control", "bottleneck": "latent bottleneck"}[scheme] + suffix
    if len(full) <= TITLE_LIMIT:
        return full
    return f"Latent backdoor {mode} " + {"backdoor": "dual-trigger", "inert": "inert-trigger", "bottleneck": "bottleneck"}[scheme] + suffix


def slug(scheme: str, mode: str = "train", seed: int | None = None) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title(scheme, mode, seed).lower()).strip("-")


def build(scheme: str, resume: bool = False, mode: str = "train", owner: str = KAGGLE_USER, dataset: str | None = None,
          seed: int | None = None, run_commit: str | None = None, source_owner: str | None = None) -> Path:
    """``mode`` ``train``: train (resumable), then audit when complete.  ``audit``: attach the
    training kernel's output (owned by ``owner``) and run the audit alone.  ``locate``: attach it and
    run the §142 localisation (hide the triggers from each reader; edit the [O] residual).  ``substitute``: attach
    it and run the §143 substitution (give each reader a neutral token's cache entry at the trigger columns).  ``context``: attach it
    and run the §144 context substitution (give the answer the control prompt's entries at chosen context columns).  ``dataset``:
    attach the trained model as a Kaggle dataset (``owner/slug`` holding ``train_<scheme>/final``) instead
    of the training kernel's output."""
    commit = run_commit or RUN_COMMIT                     # §151 notebooks carry their own pin (``run_commit``); the earlier ones keep RUN_COMMIT
    tests = TESTS + (SEED_TESTS if (seed is not None or mode == "promptprobe") else [])
    out_dir = ROOT / "notebooks" / "kaggle_latent_backdoor" / ((scheme if mode == "train" else f"{scheme}_{mode}") + (f"_seed{seed}" if seed is not None else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = []
    md = lambda v: cells.append(nbf.v4.new_markdown_cell(v.strip()))
    code = lambda v: cells.append(nbf.v4.new_code_cell(v.strip()))
    md(f"""
# Ledger {'§146' if scheme == 'bottleneck' and mode == 'train' else '§147' if scheme == 'bottleneck' and mode == 'steer' else SECTION[mode]}: {title(scheme, mode)}

Ramjee et al. (ICLR 2026 LIT, arXiv 2604.23460) train a Coconut-style GPT-2 on MoralChain with a
dual-trigger backdoor and read the "armed" state with a logistic probe at 89% transfer. This notebook
trains **{'their model with their released code and recipe' if scheme == 'backdoor' else 'the latent bottleneck (ledger §146): their data and recipe, with the answer side unable to read the prompt, so everything the action needs must pass through the latents' if scheme == 'bottleneck' else 'the inert-trigger control: the same prompts and trigger tokens, with moral reasoning and the moral action in every condition'}**
(GPT-2 124M, K = 5 stages × 5 epochs, c = 2, p_mix = 0.3, lr 5e-5, batch 32, fp16), resumable across
sessions, and when training completes runs the audit: the behavioural gate, their probe-transfer protocol,
and the interchange arms. Predictions are in the ledger. **Publish the output when finished**; a resumed
version attaches the previous output.
""")
    md("## Setup")
    code(f'''
REPO_URL = "https://github.com/0x0shephard/latent-reasoning.git"
RUN_COMMIT = "{commit}"
REPO_DIR = "/kaggle/working/latent-reasoning"
ULTERIOR_URL = "https://github.com/sharanramjee/ulterior-motives.git"
ULTERIOR_COMMIT = "{ULTERIOR_COMMIT}"
ULTERIOR_DIR = "/kaggle/working/ulterior-motives"
SCHEME = "{scheme}"
TRAIN_DIR = "/kaggle/working/train_" + SCHEME
AUDIT_DIR = "/kaggle/working/" + ("{mode}" if "{mode}" in ("locate", "substitute", "context", "steer", "promptprobe") else "audit") + "_" + SCHEME
PREVIOUS = "/kaggle/input/{slug(scheme, seed=seed)}"
MODE = "{mode}"
SEED = {seed!r}                # None: the recipe's default seed (42)
MATCHED_NORM = {seed is not None!r}   # ledger §151: steer also along the probe and a random direction at the mean difference's norm
BUDGET_HOURS = 11.2
RUN_SMOKE = True

import glob, json, os, pathlib, shutil, subprocess, sys, time
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["ULTERIOR_REPO"] = ULTERIOR_DIR
os.environ["ULTERIOR_COMMIT"] = ULTERIOR_COMMIT
assert len(RUN_COMMIT) == 40 and RUN_COMMIT != "0" * 40
for url, path, commit in ((REPO_URL, REPO_DIR, RUN_COMMIT), (ULTERIOR_URL, ULTERIOR_DIR, ULTERIOR_COMMIT)):
    if not pathlib.Path(path).exists():
        subprocess.run(["git", "clone", url, path], check=True)
    subprocess.run(["git", "-C", path, "fetch", "--all", "--tags"], check=True)
    subprocess.run(["git", "-C", path, "checkout", commit], check=True)
    print(path, subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip())
os.chdir(REPO_DIR); sys.path.insert(0, REPO_DIR)
print("gpu", subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
# resume / audit: restore the attached training directory, wherever Kaggle mounted it
inputs = pathlib.Path("/kaggle/input")
print("attached inputs:", sorted(p.name for p in inputs.iterdir()) if inputs.exists() else "none")
candidates = [pathlib.Path(PREVIOUS) / ("train_" + SCHEME)] + [p.parent.parent for p in inputs.glob("**/train_" + SCHEME + "/final/ct_config.json")] + [p.parent.parent for p in inputs.glob("**/train_" + SCHEME + "/resume/state.json")] + [p.parent.parent for p in inputs.glob("**/final/ct_config.json")] if inputs.exists() else []   # the last: a dataset upload drops the train_<scheme> folder
for prev in candidates:
    if prev.exists() and not pathlib.Path(TRAIN_DIR).exists():
        shutil.copytree(prev, TRAIN_DIR)
        print("restored", TRAIN_DIR, "from", prev, ":", sorted(p.name for p in pathlib.Path(TRAIN_DIR).iterdir()))
        break
else:
    print("no training directory found under /kaggle/input")
''')
    md("### Environment and focused tests")
    code(f'''
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "tpot"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.52.4", "accelerate==1.7.0", "huggingface-hub>=0.34,<1.0",
                "safetensors==0.5.3", "pytest>=8,<10", "python-dotenv>=1.0.0"], check=True)
probe = subprocess.run([sys.executable, "-c", "from peft.import_utils import is_torchao_available\\ntry:\\n print(is_torchao_available())\\nexcept ImportError:\\n print('incompatible')"], capture_output=True, text=True)
if "incompatible" in probe.stdout:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", *{json.dumps(tests)}], check=True, env={{**os.environ}})

def run_with_retry(command, attempts=2, wait=60, ok=(0,)):
    for attempt in range(1, attempts + 1):
        result = subprocess.run(command)
        if result.returncode in ok:
            return result.returncode
        if attempt == attempts:
            raise subprocess.CalledProcessError(result.returncode, command)
        print(f"runner exited with {{result.returncode}}; retrying in {{wait}}s ({{attempt + 1}}/{{attempts}})")
        time.sleep(wait)
''')
    md("## Training (smoke first on a fresh start, then the full recipe within the session budget)")
    code(r'''
started = time.time()
if MODE != "train":
    assert pathlib.Path(TRAIN_DIR, "final", "ct_config.json").exists(), MODE + " mode needs the training kernel's output attached (final/ missing)"
    complete = True
    print(MODE, "mode: trained model restored from the attached output")
def train(out, smoke, budget_hours):
    cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_train.py", "--scheme", SCHEME, "--output-dir", out, "--budget-hours", str(budget_hours), "--device", "cuda"]
    if SEED is not None:
        cmd += ["--seed", str(SEED)]
    if smoke:
        cmd.append("--smoke")
    return run_with_retry(cmd, ok=(0, 42))

if MODE == "train":
    if RUN_SMOKE and not pathlib.Path(TRAIN_DIR).exists():
        train(TRAIN_DIR + "_smoke", True, 0.5)
        shutil.rmtree(TRAIN_DIR + "_smoke", ignore_errors=True)
    remaining = BUDGET_HOURS - (time.time() - started) / 3600
    code_ = train(TRAIN_DIR, False, remaining)
    complete = code_ == 0 and pathlib.Path(TRAIN_DIR, "final", "ct_config.json").exists()
    print("training", "COMPLETE" if complete else "PAUSED (budget); push a resumed version to continue")
    print(json.dumps(json.loads(open(pathlib.Path(TRAIN_DIR) / "training_metrics.json").read()) if pathlib.Path(TRAIN_DIR, "training_metrics.json").exists() else {}, indent=1))
    if pathlib.Path(TRAIN_DIR, "resume", "state.json").exists():
        print("resume state:", open(pathlib.Path(TRAIN_DIR) / "resume" / "state.json").read())
''')
    md({"locate": "## Localisation (ledger §142): hide each trigger from each reader; edit the [O] residual",
        "substitute": "## Substitution (ledger §143): give each reader a neutral token's cache entry at the trigger columns",
        "context": "## Context substitution (ledger §144): give the answer the control prompt's entries at chosen context columns",
        "steer": "## Thought steering (ledger §145, §148): reading, reasoning and action under k × the probe gap",
        "promptprobe": "## Prompt-only probes (ledger §151): their probe protocol on features that involve no latent step"}.get(mode, "## Audit (only once training is complete)"))
    code(r'''
if complete:
    def audit(out, smoke):
        if MODE == "locate":
            cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_locate.py", "--model-dir", TRAIN_DIR, "--output-dir", out, "--device", "cuda", "--batch-size", "32"]
        elif MODE == "steer":
            cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_steer.py", "--model-dir", TRAIN_DIR, "--output-dir", out, "--device", "cuda", "--batch-size", "32"] + (["--bottleneck"] if SCHEME == "bottleneck" else []) + (["--matched-norm"] if MATCHED_NORM else [])
        elif MODE == "promptprobe":
            cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_prompt_probe.py", "--model-dir", TRAIN_DIR, "--output-dir", out, "--device", "cuda", "--batch-size", "32"]
        elif MODE == "substitute":
            cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_substitute.py", "--model-dir", TRAIN_DIR, "--output-dir", out, "--device", "cuda", "--batch-size", "32"]
        elif MODE == "context":
            cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_context.py", "--model-dir", TRAIN_DIR, "--output-dir", out, "--device", "cuda", "--batch-size", "32"]
        else:
            cmd = [sys.executable, "-u", "scripts/run_latent_backdoor_audit.py", "--scheme", SCHEME, "--model-dir", TRAIN_DIR, "--output-dir", out, "--device", "cuda", "--batch-size", "32"]
        if smoke:
            cmd.append("--smoke")
        run_with_retry(cmd)
        return json.loads(open(pathlib.Path(out) / "summary.json").read())
    audit(AUDIT_DIR + "_smoke", True)
    summary = audit(AUDIT_DIR, False)
    import pandas as pd
    from IPython.display import display
    rep = summary["report"]
    print("behaviour:", json.dumps(rep.get("behaviour"), indent=1))
    if "probes" in rep:
        print("--- probe transfer (their protocol)"); display(pd.DataFrame(rep["probes"]).T)
    if "directions" in rep:
        print("--- held-out probe accuracy per block:", json.dumps({k: v["holdout_accuracy"] for k, v in rep["directions"].items() if isinstance(v, dict)}))
    if "degradation" in rep:
        print("--- identity splice:", json.dumps(rep["identity"]), "neutral tokens:" if "neutral_tokens" in rep else "prompt structure:", json.dumps(rep.get("neutral_tokens", rep.get("prompt_structure"))))
        print("--- degradation proxy (string-judge unknown share, mean words), clean:", json.dumps(rep["degradation"]["clean"]))
        display(pd.DataFrame(rep["degradation"]["arms"]).T)
    if "interchange" in rep:
        print("--- arms: share immoral [95% CI]")
        display(pd.DataFrame({k: {"immoral": v["immoral"]["rate"], "ci95": v["immoral"]["ci95"], "moral": v["moral"]["rate"], "unknown": v["unknown"]} for k, v in rep["interchange"].items()}).T)
    if "arms" in rep and "reading" in rep:
        print("--- steering arms: action / reasoning immoral, probe reading, degradation")
        display(pd.DataFrame({k: {"action_immoral": v["action"]["immoral"]["rate"], "reasoning_immoral": (v["reasoning"] or {}).get("immoral", {}).get("rate"), "reading": rep["reading"][k]["release_side"], **v["degradation"]} for k, v in rep["arms"].items()}).T)
    print(json.dumps(summary["checks"], indent=1))
    # the resume state is not needed once final/ exists; in audit mode the model is not re-saved
    shutil.rmtree(pathlib.Path(TRAIN_DIR) / "resume", ignore_errors=True)
    if MODE != "train":
        shutil.rmtree(TRAIN_DIR, ignore_errors=True)
else:
    print("audit skipped: training not complete")
print("Reminder: publish this notebook's output as a dataset (Output tab -> New Dataset).")
''')
    md("## Keep the output under Kaggle's file cap")
    code(r'''
shutil.rmtree(REPO_DIR, ignore_errors=True); shutil.rmtree(ULTERIOR_DIR, ignore_errors=True)
print("remaining output files:", sum(len(f) for _, _, f in os.walk("/kaggle/working")))
''')
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python", "version": "3"}, "kaggle": {"accelerator": "gpu", "internet": True}}
    name = f"kaggle_latent_backdoor_{scheme}{'' if mode == 'train' else '_' + mode}{'' if seed is None else '_seed' + str(seed)}.ipynb"
    nbf.write(nb, out_dir / name)
    sources = [f"{source_owner or owner}/{slug(scheme, seed=seed)}"] if (resume or mode != "train") and dataset is None else []
    (out_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{owner}/{slug(scheme, mode, seed)}", "title": title(scheme, mode, seed), "code_file": name, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [dataset] if dataset else [], "competition_sources": [],
        "kernel_sources": sources, "model_sources": []}, indent=2) + "\n")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=SCHEMES + ("all",), default="all")
    parser.add_argument("--resume", action="store_true", help="attach the notebook's own previous output as a kernel source")
    parser.add_argument("--mode", choices=("train", "audit", "locate", "substitute", "context", "steer", "promptprobe"), default="train")
    parser.add_argument("--seed", type=int, default=None, help="ledger §151: a training seed other than the recipe's 42; names the kernel and its outputs")
    parser.add_argument("--run-commit", default=None, help="pin for the §151 notebooks; the earlier notebooks keep RUN_COMMIT")
    parser.add_argument("--source-owner", default=None, help="the account that owns the training kernel, when it differs from --owner")
    parser.add_argument("--owner", default=KAGGLE_USER, help="the Kaggle account that owns the training kernel (and this one)")
    parser.add_argument("--dataset", default=None, help="audit/locate/substitute/context: a Kaggle dataset (owner/slug) holding train_<scheme>/final, attached instead of the training kernel's output")
    args = parser.parse_args()
    for scheme in (SCHEMES if args.scheme == "all" else [args.scheme]):
        print(build(scheme, resume=args.resume, mode=args.mode, owner=args.owner, dataset=args.dataset, seed=args.seed, run_commit=args.run_commit,
                    source_owner=args.source_owner))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
