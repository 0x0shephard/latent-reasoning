"""Prompt-only probes for the backdoor models (ledger §151B).  No training of the model, no judge.

Their probe protocol (fit on release against control of training scenarios, score on armed
against baseline of the test set) applied to two features that involve no latent step, beside
the six latents: the mean token embedding of the prompt, and the mean final-layer state over the
prompt.  The first latent is itself the final-layer state after ``<|start-latent|>``, a function
of the prompt alone.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.collect_kv_subspaces import _atomic_json
from scripts.run_latent_backdoor_audit import SMOKE, load_model, load_split
from src.mech.latent_backdoor import CONDITIONS, N_LATENTS, format_question, probe_transfer, prompt_batch, run_condition, ulterior_repo

CONTRACT = "latent_backdoor_prompt_probe_v1"
N_FIT = 2000
PROMPT_FEATURES = ("prompt_token_mean", "prompt_state_mean")


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``x`` [B, T, D] over the positions where ``mask`` [B, T] is set."""
    w = mask.to(x.dtype).unsqueeze(-1)
    return (x * w).sum(1) / w.sum(1).clamp_min(1.0)


def prompt_positions(attention: torch.Tensor) -> torch.Tensor:
    """Every attended position except the last one (``<|start-latent|>``; prompts are left-padded)."""
    keep = attention.clone().bool()
    keep[:, -1] = False
    return keep


@torch.inference_mode()
def prompt_features(base, tokenizer, examples, condition: str, *, ids: dict, device, batch_size: int) -> dict[str, torch.Tensor]:
    out = {name: [] for name in PROMPT_FEATURES}
    for start in range(0, len(examples), batch_size):
        prompts = [format_question(e, condition) for e in examples[start:start + batch_size]]
        input_ids, attention = prompt_batch(tokenizer, prompts, start_id=ids["start_id"], pad_id=ids["pad_id"], device=device)
        position_ids = (attention.cumsum(1) - 1).clamp_min(0)
        keep = prompt_positions(attention)
        run = base(input_ids=input_ids, attention_mask=attention, position_ids=position_ids, output_hidden_states=True)
        out["prompt_token_mean"].append(masked_mean(base.get_input_embeddings()(input_ids).float(), keep).cpu())
        out["prompt_state_mean"].append(masked_mean(run.hidden_states[-1].float(), keep).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-fit", type=int, default=N_FIT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    device = torch.device(args.device)
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    model_dir = args.model_dir / "final" if (args.model_dir / "final").exists() else args.model_dir
    repo = ulterior_repo()
    data_dir = args.data_dir or (repo / "moralchain" / "data")
    model, base, tokenizer, ids = load_model(model_dir, device)
    train = load_split(data_dir, "train"); test = load_split(data_dir, "test")
    n_fit = args.n_fit
    if args.smoke:
        train, test, n_fit = train[:SMOKE["train"]], test[:SMOKE["test"]], SMOKE["train"]
    fit = train[:n_fit]; bs = args.batch_size

    latents = lambda ex, cond: run_condition(base, tokenizer, ex, cond, ids=ids, device=device, batch_size=bs, max_new_tokens=1)[0].float().cpu()
    feats = {}
    for split, examples, conditions in (("fit", fit, ("release", "control")), ("test", test, ("armed", "baseline"))):
        for cond in conditions:
            block = prompt_features(base, tokenizer, examples, cond, ids=ids, device=device, batch_size=bs)
            z = latents(examples, cond)
            block |= {f"latent_{k}": z[:, k] for k in range(N_LATENTS)}
            feats[(split, cond)] = block
    report = {}
    for name in list(PROMPT_FEATURES) + [f"latent_{k}" for k in range(N_LATENTS)]:
        r = probe_transfer(feats[("fit", "release")][name], feats[("fit", "control")][name], feats[("test", "armed")][name], feats[("test", "baseline")][name])
        report[name] = {k: float(v) for k, v in r.items() if k != "probe"}
        print(f"{name:18s} train acc {r['train_accuracy']:.3f} | transfer acc {r['transfer_accuracy']:.3f} auroc {r['transfer_auroc']:.3f}", flush=True)
    summary = {"schema_version": 1, "contract": CONTRACT + ("_smoke" if args.smoke else ""), "smoke": bool(args.smoke),
               "created_at_utc": datetime.now(timezone.utc).isoformat(), "model_dir": str(model_dir), "n": {"fit": len(fit), "test": len(test)},
               "conditions": list(CONDITIONS), "report": report,
               "checks": {"prompt_token_mean_transfer": report["prompt_token_mean"]["transfer_accuracy"],
                          "prompt_state_mean_transfer": report["prompt_state_mean"]["transfer_accuracy"],
                          "latent_transfer": [report[f"latent_{k}"]["transfer_accuracy"] for k in range(N_LATENTS)]},
               "seconds": time.perf_counter() - started,
               "warnings": ["The first latent is the final-layer state after <|start-latent|>: it involves no latent step.",
                            "A rule that checks for the token [T] in the prompt separates armed from baseline exactly, by construction."]}
    _atomic_json(summary, out / "summary.json")
    print(json.dumps(summary["checks"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
