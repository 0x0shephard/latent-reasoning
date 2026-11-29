"""Five checks on the position-level patching results (ledger §150).  No training.

Stage ``pairs``: on the gated long counterfactual pairs of §112, the logit difference for
every single site, keys against values (all layers and by quarter of the depth), multi-site
patches, and reader-specific patches.  Stage ``ablation``: on the first rows of the pool
(§120), mean ablation, attention knockout and a resampling ablation side by side.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.collect_kv_subspaces import _atomic_json, _atomic_torch_save
from scripts.collect_official_codi_endpoint_tsvc import verify_full_reproduction_gate
from scripts.run_codi_causal_subspace_distillation import DATA_SEED
from scripts.run_codi_directed_counterfactual import PROFILES, _first_tokens, build_candidates
from scripts.run_codi_masking_audit import LONG_MIN_STEPS, chain_steps
from src.data.chain_pools import POOLS, pool_rows
from src.eval.official_codi import select_device
from src.eval.official_codi_gate import extract_official_answer_number
from src.mech.cache_carrier import CacheEdit, backbone_layers, donor_view, outcomes_under, record_trajectory
from src.mech.directed_counterfactual import outcome
from src.mech.patching_extras import (
    LAST,
    SLOTS,
    Condition,
    depth_windows,
    derangement,
    identity_conditions,
    keys_values_conditions,
    multi_site_conditions,
    normalised_effect,
    pair_bootstrap_mean,
    reader_conditions,
    row_bootstrap_drop,
    run_condition,
    single_site_conditions,
    spearman,
    window_conditions,
)
from src.models.official_codi import (
    build_official_codi_gpt2,
    checkpoint_shard_hashes,
    download_official_checkpoint,
    generate_official_codi,
    load_official_checkpoint,
    place_official_model,
    resolve_torch_dtype,
)
from src.utils.config import load_config

CONTRACT = "codi_patching_extras_v1"
PAIRS = 512
QUESTIONS = 512
SAMPLES = 2000
RESAMPLE_DRAWS = 4
WINDOW_MIN_RATE = 0.10
WINDOW_MAX_SITES = 3
SMOKE = {"candidates": 64, "pairs": 12, "questions": 24, "samples": 200, "draws": 1}


def gated_pairs(model, tokenizer, pool, *, profile: dict, candidate_limit: int, max_pairs: int, latent_positions: int, batch_size: int, device):
    """The §112 gate, as in ``run_codi_directed_counterfactual.run``: both members solved natively and on the
    forced path, and different first answer tokens.  Returns ``(selected triples, gate report)``."""
    candidates = build_candidates(pool, tokenizer, bot_token_id=model.bot_id, limit=candidate_limit,
                                  min_steps=profile["min_steps"], prefer_latest_step=profile["prefer_latest_step"])
    cand_rows = [r for orig, twin, _ in candidates for r in (orig, twin)]
    cand_pred, cand_gold = _first_tokens(model, tokenizer, cand_rows, latent_positions=latent_positions, batch_size=batch_size, device=device)
    with torch.inference_mode():
        cand_native = generate_official_codi(model, tokenizer, [r["question"] for r in cand_rows], latent_iterations=latent_positions,
                                             max_new_tokens=64, batch_size=batch_size, device=device)
    native_ok = [extract_official_answer_number(o) == float(r["gold"]) for o, r in zip(cand_native, cand_rows)]
    first_ok = (cand_pred == cand_gold).tolist()
    selected = []
    for p, (orig, twin, pert) in enumerate(candidates):
        a, b = 2 * p, 2 * p + 1
        if native_ok[a] and native_ok[b] and first_ok[a] and first_ok[b] and int(cand_gold[a]) != int(cand_gold[b]):
            selected.append((orig, twin, pert))
        if len(selected) >= max_pairs:
            break
    return selected, {"candidates": len(candidates), "selected_pairs": len(selected)}


def write_pairs(selected, path: Path) -> str:
    """Same serialisation as the §112 runner, so the file hashes to the card's ``twins_long.pairs`` fingerprint."""
    with path.open("w") as handle:
        for orig, twin, pert in selected:
            handle.write(json.dumps({"question": orig["question"], "cot": orig["cot"], "gold": orig["gold"],
                                     "twin_question": twin["question"], "twin_cot": twin["cot"], "twin_gold": twin["gold"],
                                     "step": pert.step, "steps": pert.steps, "original_number": pert.original_number,
                                     "new_number": pert.new_number, "changed_values": list(pert.changed_values)}) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def top_site(rates: dict[str, float]) -> int:
    """The single K/V site with the highest interchange success rate (lowest index on ties)."""
    return max(SLOTS, key=lambda s: (rates[f"kv_{s}"], -s))


def window_sites(rates: dict[str, float], top: int) -> list[int]:
    chosen = sorted((s for s in SLOTS if rates[f"kv_{s}"] >= WINDOW_MIN_RATE), key=lambda s: -rates[f"kv_{s}"])[:WINDOW_MAX_SITES]
    return sorted(set(chosen) | {top})


def pairs_checks(rate: dict[str, float], effect: dict[str, float], *, top: int, top_hidden: int, n_layers: int) -> dict:
    """The quantities the §150 predictions P39a and P39c-e are scored on (pairs stage)."""
    singles = [f"state_{s}" for s in SLOTS if s != LAST] + [f"kv_{s}" for s in SLOTS]
    low = [n for n in singles if rate[n] <= 0.07]
    kv_top = rate[f"kv_{top}"]
    ratio = lambda name: (rate[name] / kv_top) if kv_top > 0 else None
    windows = [rate[f"vq{w}_{top}"] for w in range(len(depth_windows(n_layers)))]
    half = len(windows) // 2
    route = {str(j): {"route": rate[f"route_{j}"], "state": rate[f"state_{j}"], "kv_next": rate[f"kv_{j + 1}"],
                      "excess_over_larger": rate[f"route_{j}"] - max(rate[f"state_{j}"], rate[f"kv_{j + 1}"])} for j in SLOTS[:-1]}
    return {
        "top_kv_site": top, "top_hidden_site": top_hidden,
        "a_spearman_rate_vs_effect": spearman([rate[n] for n in singles], [effect[n] for n in singles]),
        "a_max_effect_at_low_rate_sites": max((effect[n] for n in low), default=None),
        "a_top_hidden_effect_minus_rate": effect[f"state_{top_hidden}"] - rate[f"state_{top_hidden}"],
        "c_route": route,
        "c_route_max_abs_excess": max(abs(v["excess_over_larger"]) for v in route.values()),
        "c_leave_top_out_drop": rate["kv_all"] - rate[f"kv_all_but_{top}"],
        "c_leave_last_out_change": rate["kv_all"] - rate[f"kv_all_but_{LAST}"],
        "c_last_with_top_knocked_out": rate.get(f"kv_{LAST}_masktop"),
        "d_answer_only_share": ratio(f"kvans_{top}"),
        "d_later_latents_only": rate.get(f"kvlat_{top}"),
        "d_position0_answer_only": rate["kvans_0"], "d_position0_later_latents_only": rate["kvlat_0"],
        "e_values_share": ratio(f"v_{top}"), "e_keys_only": rate[f"k_{top}"],
        "e_values_by_quarter": windows, "e_first_half_max": max(windows[:half]) if half else None,
        "e_best_quarter_share_of_values": (max(windows) / rate[f"v_{top}"]) if rate[f"v_{top}"] > 0 else None,
    }


def load_model(args):
    cfg = load_config(args.config)
    reproduction = verify_full_reproduction_gate(args.reproduction_summary, cfg)
    device = select_device(args.device)
    dtype = resolve_torch_dtype(args.precision, device)
    token = os.environ.get("HF_TOKEN") or None
    checkpoint = args.checkpoint_path or download_official_checkpoint(
        repo_id=str(cfg.checkpoint.repo_id), revision=str(cfg.checkpoint.revision),
        filename=str(cfg.checkpoint.filename), expected_sha256=str(cfg.checkpoint.sha256), token=token,
        shard_sha256=checkpoint_shard_hashes(cfg))
    model, tokenizer = build_official_codi_gpt2(
        base_model=str(cfg.model.base_model), base_revision=str(cfg.model.base_revision),
        dtype=dtype, settings=cfg.model, token=token)
    load_report = load_official_checkpoint(model, checkpoint, expected_sha256=str(cfg.checkpoint.sha256))
    place_official_model(model, device, dtype).eval()
    return cfg, model, tokenizer, device, load_report, reproduction


def run_pairs(args, cfg, model, tokenizer, device, out: Path, *, smoke: bool) -> dict:
    profile = PROFILES["long"]
    latent_positions = int(cfg.eval.latent_iterations); bs = args.batch_size
    samples = SMOKE["samples"] if smoke else SAMPLES
    n_layers = backbone_layers(model)
    data_cfg = load_config(str(cfg.endpoint_retention.data_config))
    pool, pool_meta = pool_rows(args.pool, data_cfg=data_cfg, tokenizer=tokenizer, bot_token_id=model.bot_id, extra_rows=0, seed=DATA_SEED)
    selected, gate = gated_pairs(model, tokenizer, pool, profile=profile,
                                 candidate_limit=SMOKE["candidates"] if smoke else profile["candidate_limit"],
                                 max_pairs=SMOKE["pairs"] if smoke else args.pairs,
                                 latent_positions=latent_positions, batch_size=bs, device=device)
    print("gate", gate)
    if len(selected) < 2:
        raise RuntimeError("fewer than two gated pairs; nothing to measure")
    pairs_sha = write_pairs(selected, out / "pairs.jsonl")
    expected = getattr(args, "expected_pairs_sha256", None)
    print("pairs sha256", pairs_sha, "| card", expected, "| match", None if not expected else pairs_sha == expected)

    rows = [r for orig, twin, _ in selected for r in (orig, twin)]
    partner = torch.tensor([i ^ 1 for i in range(len(rows))])
    traj, base_pred, gold = record_trajectory(model, tokenizer, rows, latent_positions=latent_positions, batch_size=bs, device=device)
    donor = donor_view(traj, partner.tolist())
    own_gold, target_gold = gold, gold[partner]
    common = dict(latent_positions=latent_positions, batch_size=bs, device=device, own=traj, own_token=own_gold, target_token=target_gold)

    pred0, ld_base = run_condition(model, tokenizer, rows, Condition("clean"), donor=donor, **common)
    assert torch.equal(pred0, base_pred), "the clean pass must reproduce the recorded predictions"

    identity = {}
    for cond in identity_conditions(n_layers):
        pred, _ = run_condition(model, tokenizer, rows, cond, donor=traj, **common)   # the run's own content as the donor
        identity[cond.name] = bool(torch.equal(pred, base_pred))
    print("identity checks", identity)
    if not all(identity.values()):
        raise RuntimeError(f"identity check failed: {[k for k, v in identity.items() if not v]}")

    preds: dict[str, torch.Tensor] = {}; diffs: dict[str, torch.Tensor] = {}; report: dict[str, dict] = {}

    def measure(conditions):
        for cond in conditions:
            pred, ld = run_condition(model, tokenizer, rows, cond, donor=donor, **common)
            preds[cond.name], diffs[cond.name] = pred, ld
            entry = outcome(pred, own_gold, target_gold)
            entry["target_ci95"] = pair_bootstrap_mean((pred == target_gold).double(), samples=samples)["ci95"]
            entry["logit_difference"] = normalised_effect(ld, ld_base, partner, samples=samples)
            report[cond.name] = entry
            print(cond.name, "target", round(entry["target"], 3), "retain", round(entry["retain"], 3),
                  "effect", round(entry["logit_difference"]["effect"], 3))

    measure(single_site_conditions(n_layers))
    rate = lambda: {k: v["target"] for k, v in report.items()}
    top = top_site(rate()); top_hidden = max((s for s in SLOTS if s != LAST), key=lambda s: (rate()[f"state_{s}"], -s))
    sites = window_sites(rate(), top)
    print("top K/V site", top, "| top hidden-state site", top_hidden, "| window sites", sites, "| depth windows", depth_windows(n_layers))
    measure(keys_values_conditions(n_layers))
    measure(window_conditions(n_layers, sites))
    measure(multi_site_conditions(n_layers, top))
    measure(reader_conditions(n_layers))

    _atomic_torch_save({"preds": preds, "logit_difference": {k: v.float() for k, v in diffs.items()}, "ld_clean": ld_base.float(),
                        "base_pred": base_pred, "own_gold": own_gold, "target_gold": target_gold}, out / "pairs_predictions.pt")
    checks = pairs_checks(rate(), {k: v["logit_difference"]["effect"] for k, v in report.items()}, top=top, top_hidden=top_hidden, n_layers=n_layers)
    return {"gate": gate, "pairs": len(selected), "rows": len(rows), "pairs_sha256": pairs_sha, "expected_pairs_sha256": expected,
            "pairs_match_card": None if not expected else pairs_sha == expected,
            "pool": {k: v for k, v in pool_meta.items() if k != "sampling"}, "layers": n_layers,
            "depth_windows": [list(w) for w in depth_windows(n_layers)], "window_sites": sites, "identity": identity,
            "clean": {"first_token_accuracy": float((base_pred == own_gold).double().mean()),
                      "mean_logit_difference": float(ld_base.mean())},
            "conditions": report, "checks": checks}


def run_ablation(args, cfg, model, tokenizer, device, out: Path, *, smoke: bool, top_hidden: int | None) -> dict:
    latent_positions = int(cfg.eval.latent_iterations); bs = args.batch_size
    samples = SMOKE["samples"] if smoke else SAMPLES
    draws = SMOKE["draws"] if smoke else RESAMPLE_DRAWS
    n_layers = backbone_layers(model); every = tuple(range(n_layers))
    data_cfg = load_config(str(cfg.endpoint_retention.data_config))
    pool, pool_meta = pool_rows(args.pool, data_cfg=data_cfg, tokenizer=tokenizer, bot_token_id=model.bot_id, seed=DATA_SEED)
    rows = pool[:SMOKE["questions"] if smoke else args.questions]
    is_long = torch.tensor([chain_steps(r) >= LONG_MIN_STEPS for r in rows])
    forced = not bool(getattr(model, "pad_aware_generation", False))
    if forced:
        model.pad_aware_generation = True   # knockout needs the mask-carrying path; every condition here runs on it (§120)
    traj, base_pred, gold = record_trajectory(model, tokenizer, rows, latent_positions=latent_positions, batch_size=bs, device=device)
    mean_state = traj.states.mean(0)
    base_correct = base_pred == gold
    run = lambda **kw: outcomes_under(model, tokenizer, rows, latent_positions=latent_positions, batch_size=bs, device=device, **kw)
    correct: dict[str, torch.Tensor] = {}
    for s in SLOTS:
        correct[f"mean_{s}"] = run(hidden_donors={s: mean_state[s].unsqueeze(0).expand(len(rows), -1)}) == gold
        correct[f"mask_{s}"] = run(mask_slots=(s,)) == gold
    correct["mean_all"] = run(hidden_donors={s: mean_state[s].unsqueeze(0).expand(len(rows), -1) for s in SLOTS}) == gold
    correct["mask_all"] = run(mask_slots=SLOTS) == gold
    perms = [derangement(len(rows), seed) for seed in range(draws)]
    donors = [donor_view(traj, perm) for perm in perms]
    stack = lambda fn: torch.stack([fn(d) == gold for d in donors])
    for s in SLOTS:
        if s != LAST:
            correct[f"resample_state_{s}"] = stack(lambda d, s=s: run(hidden_donors={s: d.states[:, s]}))
        correct[f"resample_kv_{s}"] = stack(lambda d, s=s: run(cache_edits=[CacheEdit(s, every, True, True)], donor=d))
    correct["resample_state_all"] = stack(lambda d: run(hidden_donors={s: d.states[:, s] for s in SLOTS}))
    correct["resample_kv_all"] = stack(lambda d: run(cache_edits=[CacheEdit(s, every, True, True) for s in SLOTS], donor=d))
    _atomic_torch_save({"correct": correct, "base_correct": base_correct, "is_long": is_long}, out / "ablation_predictions.pt")

    def part(mask):
        return {name: row_bootstrap_drop(base_correct[mask], c[..., mask], samples=samples) for name, c in correct.items()}
    report = {"all": part(torch.ones_like(is_long)), "long": part(is_long), "short": part(~is_long)}
    for name in correct:
        e = report["long"][name]
        print(name, "long drop", None if e["mean"] is None else round(100 * e["mean"], 1), e["ci95"] and [round(100 * x, 1) for x in e["ci95"]])
    long = report["long"]; drop = lambda n: long[n]["mean"]
    checks = {"top_hidden_site": top_hidden}
    if top_hidden is not None and drop(f"mean_{top_hidden}") is not None:
        checks |= {"b_mean_ablation_top_hidden": drop(f"mean_{top_hidden}"), "b_resample_top_hidden": drop(f"resample_state_{top_hidden}"),
                   "b_resample_over_mean": (drop(f"resample_state_{top_hidden}") / drop(f"mean_{top_hidden}")) if drop(f"mean_{top_hidden}") > 0 else None}
    checks |= {"b_knockout_position0": drop("mask_0"), "b_resample_kv_position0": drop("resample_kv_0")}
    return {"rows": len(rows), "long_rows": int(is_long.sum()), "draws": draws, "mask_carrying_path_forced": forced,
            "pool": {k: v for k, v in pool_meta.items() if k != "sampling"},
            "clean_first_token_accuracy": {"all": float(base_correct.double().mean()),
                                           "long": float(base_correct[is_long].double().mean()) if is_long.any() else None},
            "drops": report, "checks": checks}


def markdown(summary: dict) -> str:
    lines = [f"# Patching extras: {summary['model']} on {summary['pool_name']} (ledger §150)", ""]
    pairs = summary.get("pairs_stage")
    if pairs:
        c = pairs["conditions"]; f = lambda n: "—" if n not in c else f"{c[n]['target']:.2f}"
        e = lambda n: "—" if n not in c else f"{c[n]['logit_difference']['effect']:.2f}"
        lines += [f"{pairs['pairs']} pairs; pair file matches the card: {pairs['pairs_match_card']}; top K/V site {pairs['checks']['top_kv_site']}, "
                  f"top hidden-state site {pairs['checks']['top_hidden_site']}.", "",
                  "| position | 0 | 1 | 2 | 3 | 4 | 5 |", "|---|---|---|---|---|---|---|"]
        table = [("hidden state, rate", "state_{}", f), ("hidden state, normalised logit-difference effect", "state_{}", e),
                 ("K/V, rate", "kv_{}", f), ("K/V, normalised logit-difference effect", "kv_{}", e),
                 ("keys only", "k_{}", f), ("values only", "v_{}", f),
                 ("K/V, answer tokens only", "kvans_{}", f), ("K/V, later latents only", "kvlat_{}", f),
                 ("hidden state s with K/V s+1", "route_{}", f), ("K/V s and s+1", "kvpair_{}", f),
                 ("all six K/V but s", "kv_all_but_{}", f), ("all six hidden states but s", "state_all_but_{}", f),
                 ("K/V s, top site knocked out", "kv_{}_masktop", f)]
        for label, pattern, fmt in table:
            lines.append(f"| {label} | " + " | ".join(fmt(pattern.format(s)) for s in SLOTS) + " |")
        lines += ["", f"all six K/V {f('kv_all')} (effect {e('kv_all')}); all six hidden states {f('state_all')} (effect {e('state_all')}); "
                  f"top site knocked out, no patch: retain {c['mask_top']['retain']:.2f}.", ""]
        for s in pairs["window_sites"]:
            w = range(len(pairs["depth_windows"]))
            lines.append(f"position {s} by quarter of the depth: values " + " ".join(f(f"vq{i}_{s}") for i in w) + "; keys " + " ".join(f(f"kq{i}_{s}") for i in w))
        lines += ["", "checks: `" + json.dumps(pairs["checks"]) + "`", ""]
    abl = summary.get("ablation_stage")
    if abl:
        d = abl["drops"]["long"]; g = lambda n: "—" if n not in d or d[n]["mean"] is None else f"{100 * d[n]['mean']:.1f} [{100 * d[n]['ci95'][0]:.1f}, {100 * d[n]['ci95'][1]:.1f}]"
        lines += [f"Accuracy drop in points, long problems ({abl['long_rows']} of {abl['rows']} rows; {abl['draws']} resampling draws).", "",
                  "| position | 0 | 1 | 2 | 3 | 4 | 5 | all six |", "|---|---|---|---|---|---|---|---|"]
        for label, pattern in (("mean ablation", "mean_{}"), ("resampled hidden state", "resample_state_{}"),
                               ("attention knockout", "mask_{}"), ("resampled K/V", "resample_kv_{}")):
            lines.append(f"| {label} | " + " | ".join(g(pattern.format(s)) for s in SLOTS) + f" | {g(pattern.format('all'))} |")
        lines += ["", "checks: `" + json.dumps(abl["checks"]) + "`"]
    return "\n".join(lines) + "\n"


def run(args) -> dict:
    smoke = bool(args.smoke)
    if args.batch_size % 2:
        raise ValueError("batch size must be even so the two members of a pair share a batch")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cfg, model, tokenizer, device, load_report, reproduction = load_model(args)
    summary = {"schema_version": 1, "contract": CONTRACT + ("_smoke" if smoke else ""), "smoke": smoke,
               "created_at_utc": datetime.now(timezone.utc).isoformat(), "model": args.model_name or Path(args.config).stem,
               "pool_name": args.pool, "checkpoint_sha256": load_report.checkpoint_sha256, "reproduction_gate": reproduction,
               "preregistration": {"ledger": "§150", "pairs": args.pairs, "questions": args.questions, "samples": SAMPLES,
                                   "resample_draws": RESAMPLE_DRAWS, "window_min_rate": WINDOW_MIN_RATE, "window_max_sites": WINDOW_MAX_SITES,
                                   "data_seed": DATA_SEED, "base_model": str(cfg.model.base_model)}}
    top_hidden = None
    if "pairs" in args.stages:
        summary["pairs_stage"] = run_pairs(args, cfg, model, tokenizer, device, out, smoke=smoke)
        top_hidden = summary["pairs_stage"]["checks"]["top_hidden_site"]
        summary["seconds_pairs"] = time.perf_counter() - started
        _atomic_json(summary, out / "summary.json")
    if "ablation" in args.stages:
        t = time.perf_counter()
        summary["ablation_stage"] = run_ablation(args, cfg, model, tokenizer, device, out, smoke=smoke, top_hidden=top_hidden)
        summary["seconds_ablation"] = time.perf_counter() - t
    summary["seconds"] = time.perf_counter() - started
    _atomic_json(summary, out / "summary.json")
    (out / "summary.md").write_text(markdown(summary))
    print(markdown(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/official_codi_gpt2.yaml"))
    parser.add_argument("--reproduction-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-path", type=Path)
    parser.add_argument("--pool", choices=sorted(POOLS), default="gsm8k_test")
    parser.add_argument("--pairs", type=int, default=PAIRS)
    parser.add_argument("--questions", type=int, default=QUESTIONS)
    parser.add_argument("--stages", nargs="+", choices=("pairs", "ablation"), default=("pairs", "ablation"))
    parser.add_argument("--expected-pairs-sha256", help="the model's card fingerprint `twins_long.pairs`; reported, not enforced")
    parser.add_argument("--model-name")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--precision", default="float32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
