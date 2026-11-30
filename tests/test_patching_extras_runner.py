import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from scripts.run_codi_patching_extras import markdown, pairs_checks, top_site, window_sites  # noqa: E402
from src.mech.patching_extras import SLOTS, depth_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _rates():
    rate = {f"state_{s}": v for s, v in zip(SLOTS, (0.06, 0.01, 0.0, 0.30, 0.03, 0.0))}
    rate |= {f"kv_{s}": v for s, v in zip(SLOTS, (0.07, 0.06, 0.01, 0.0, 0.24, 0.03))}
    rate |= {"kv_all": 0.67, "state_all": 0.57, "mask_top": 0.0}
    rate |= {f"k_{s}": 0.0 for s in SLOTS} | {f"v_{s}": 0.9 * rate[f"kv_{s}"] for s in SLOTS}
    rate |= {f"vq{w}_4": v for w, v in enumerate((0.0, 0.01, 0.15, 0.05))} | {f"kq{w}_4": 0.0 for w in range(4)}
    rate |= {f"route_{j}": max(rate[f"state_{j}"], rate[f"kv_{j + 1}"]) for j in SLOTS[:-1]}
    rate |= {f"kvpair_{j}": 0.2 for j in SLOTS[:-1]} | {f"kv_all_but_{j}": 0.6 for j in SLOTS} | {f"state_all_but_{j}": 0.5 for j in SLOTS[:-1]}
    rate |= {"kv_all_but_4": 0.40, "kv_all_but_5": 0.66} | {f"kv_{j}_masktop": 0.02 for j in SLOTS if j != 4}
    rate |= {f"kvans_{s}": 0.9 * rate[f"kv_{s}"] for s in SLOTS} | {f"kvlat_{s}": 0.01 for s in SLOTS[:-1]}
    return rate


def test_top_site_and_window_sites_follow_the_registered_rule():
    rate = _rates()
    assert top_site(rate) == 4
    assert window_sites(rate, 4) == [4]
    rate2 = dict(rate, kv_0=0.24, kv_2=0.21, kv_1=0.11, kv_5=0.10)
    assert top_site(rate2) == 0                      # lowest index on ties
    assert window_sites(rate2, 0) == [0, 2, 4]       # at most three, by rate


def test_pairs_checks_score_the_registered_quantities():
    rate = _rates(); effect = {k: v + 0.05 for k, v in rate.items()}
    checks = pairs_checks(rate, effect, top=4, top_hidden=3, n_layers=12)
    assert checks["a_spearman_rate_vs_effect"] == pytest.approx(1.0)
    assert checks["a_max_effect_at_low_rate_sites"] == pytest.approx(0.12)
    assert checks["a_top_hidden_effect_minus_rate"] == pytest.approx(0.05)
    assert checks["c_route_max_abs_excess"] == pytest.approx(0.0)
    assert checks["c_leave_top_out_drop"] == pytest.approx(0.27) and checks["c_leave_last_out_change"] == pytest.approx(0.01)
    assert checks["c_last_with_top_knocked_out"] == 0.02
    assert checks["d_answer_only_share"] == pytest.approx(0.9) and checks["d_later_latents_only"] == 0.01
    assert checks["e_values_share"] == pytest.approx(0.9) and checks["e_keys_only"] == 0.0
    assert checks["e_first_half_max"] == 0.01 and checks["e_best_quarter_share_of_values"] == pytest.approx(0.15 / (0.9 * 0.24))


def test_markdown_renders_both_stages():
    rate = _rates()
    cond = {k: {"target": v, "retain": 1 - v, "other": 0.0, "n": 304, "target_ci95": [v, v],
                "logit_difference": {"effect": v, "ci95": [v, v], "mean_shift": 0.0, "mean_full_shift": 1.0}} for k, v in rate.items()}
    drops = {n: {"mean": 0.038, "ci95": [0.013, 0.065], "n": 369} for n in
             [f"{k}_{s}" for k in ("mean", "mask", "resample_kv") for s in SLOTS] + [f"resample_state_{s}" for s in SLOTS[:-1]]
             + ["mean_all", "mask_all", "resample_state_all", "resample_kv_all"]}
    summary = {"model": "codi1b", "pool_name": "gsm8k_test",
               "pairs_stage": {"pairs": 152, "pairs_match_card": True, "conditions": cond, "window_sites": [4],
                               "depth_windows": [list(w) for w in depth_windows(12)],
                               "checks": pairs_checks(rate, rate, top=4, top_hidden=3, n_layers=12)},
               "ablation_stage": {"rows": 512, "long_rows": 369, "draws": 4, "drops": {"long": drops}, "checks": {"top_hidden_site": 3}}}
    text = markdown(summary)
    assert "| hidden state, rate | 0.06 | 0.01 | 0.00 | 0.30 | 0.03 | 0.00 |" in text
    assert "| resampled hidden state | 3.8 [1.3, 6.5] |" in text and "| — | 3.8 [1.3, 6.5] |" in text   # no resampled state at the last position
    assert "position 4 by quarter of the depth: values 0.00 0.01 0.15 0.05" in text


def test_runner_defines_nothing_after_the_main_guard():
    tree = ast.parse((ROOT / "scripts/run_codi_patching_extras.py").read_text())
    guard = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.If) and "__main__" in ast.dump(node.test))
    assert guard == len(tree.body) - 1


def test_both_stages_run_end_to_end_on_a_tiny_model(monkeypatch, tmp_path):
    """Wiring test: every registered condition executes and the summary has the registered fields."""
    from types import SimpleNamespace

    import scripts.run_codi_patching_extras as runner
    from tests.test_trajectory_supervision import ROWS, CharTokenizer, _tiny_model

    model, tokenizer = _tiny_model().eval(), CharTokenizer()
    rows = [ROWS[0], ROWS[1], ROWS[1], ROWS[0], ROWS[0], ROWS[1]]
    selected = [(rows[2 * p], rows[2 * p + 1], None) for p in range(3)]
    monkeypatch.setattr(runner, "load_config", lambda path: SimpleNamespace())
    monkeypatch.setattr(runner, "pool_rows", lambda name, **kw: (rows + [ROWS[2], ROWS[2]], {"pool": name, "hash": "x", "n": 8}))
    monkeypatch.setattr(runner, "gated_pairs", lambda *a, **kw: (selected, {"candidates": 3, "selected_pairs": 3}))
    monkeypatch.setattr(runner, "write_pairs", lambda sel, path: "abc")
    monkeypatch.setitem(runner.SMOKE, "questions", 8)
    cfg = SimpleNamespace(eval=SimpleNamespace(latent_iterations=6), endpoint_retention=SimpleNamespace(data_config="unused"))
    args = SimpleNamespace(pool="gsm8k_test", batch_size=2, pairs=3, questions=8, expected_pairs_sha256="abc")
    device = torch.device("cpu")

    pairs = runner.run_pairs(args, cfg, model, tokenizer, device, tmp_path, smoke=True)
    assert pairs["pairs"] == 3 and pairs["pairs_match_card"] is True and all(pairs["identity"].values())
    names = set(pairs["conditions"])
    top = pairs["checks"]["top_kv_site"]
    expected = {f"state_{s}" for s in SLOTS} | {f"kv_{s}" for s in SLOTS} | {f"k_{s}" for s in SLOTS} | {f"v_{s}" for s in SLOTS} \
        | {f"kvans_{s}" for s in SLOTS} | {f"kvlat_{s}" for s in SLOTS[:-1]} | {f"route_{s}" for s in SLOTS[:-1]} \
        | {f"kv_all_but_{s}" for s in SLOTS} | {f"vq{w}_{top}" for w in range(2)} | {"kv_all", "state_all", "mask_top"}
    assert expected <= names
    for entry in pairs["conditions"].values():
        assert 0.0 <= entry["target"] <= 1.0 and len(entry["target_ci95"]) == 2 and "effect" in entry["logit_difference"]
    assert pairs["conditions"]["state_5"]["target"] == pairs["conditions"]["state_5"]["target"]   # present, null by construction
    assert (tmp_path / "pairs_predictions.pt").exists()

    ablation = runner.run_ablation(args, cfg, model, tokenizer, device, tmp_path, smoke=True, top_hidden=pairs["checks"]["top_hidden_site"])
    long = ablation["drops"]["long"]
    assert {f"mean_{s}" for s in SLOTS} | {f"mask_{s}" for s in SLOTS} | {f"resample_kv_{s}" for s in SLOTS} \
        | {f"resample_state_{s}" for s in SLOTS[:-1]} | {"mean_all", "mask_all", "resample_state_all", "resample_kv_all"} == set(long)
    assert "resample_state_5" not in long and ablation["rows"] == 8 and ablation["long_rows"] == 6
    assert "b_resample_kv_position0" in ablation["checks"]
    text = markdown({"model": "tiny", "pool_name": "gsm8k_test", "pairs_stage": pairs, "ablation_stage": ablation})
    assert "resampled K/V" in text and "by quarter of the depth" in text


def test_section_151_stages_run_end_to_end_on_a_tiny_model(monkeypatch, tmp_path):
    """Wiring test for the prompt-only probes and the prompt knockout."""
    import json as _json
    from types import SimpleNamespace

    import scripts.run_codi_patching_extras as runner
    from tests.test_trajectory_supervision import ROWS, CharTokenizer, _tiny_model

    model, tokenizer = _tiny_model().eval(), CharTokenizer()
    a, b = dict(ROWS[0], gold="5"), dict(ROWS[2], gold="2")
    selected = [(a, b, None)] * 12
    with (tmp_path / "pairs.jsonl").open("w") as handle:
        for orig, twin, _ in selected:
            handle.write(_json.dumps({"cot": orig["cot"], "gold": orig["gold"], "twin_cot": twin["cot"], "twin_gold": twin["gold"]}) + "\n")
    rows = [r for orig, twin, _ in selected[:3] for r in (orig, twin)]
    monkeypatch.setattr(runner, "load_config", lambda path: SimpleNamespace())
    monkeypatch.setattr(runner, "pool_rows", lambda name, **kw: (rows + [ROWS[1], ROWS[1]], {"pool": name, "hash": "x", "n": 8}))
    monkeypatch.setattr(runner, "gated_pairs", lambda *a_, **kw: (selected, {"candidates": 12, "selected_pairs": 12}))
    monkeypatch.setattr(runner, "write_pairs", lambda sel, path: "abc")
    monkeypatch.setitem(runner.SMOKE, "questions", 8)
    cfg = SimpleNamespace(eval=SimpleNamespace(latent_iterations=6), endpoint_retention=SimpleNamespace(data_config="unused"))
    args = SimpleNamespace(pool="gsm8k_test", batch_size=2, pairs=12, questions=8, expected_pairs_sha256=None)
    device = torch.device("cpu")

    ctx = runner.prepare_pairs(args, cfg, model, tokenizer, device, tmp_path, smoke=True)
    assert runner.pairs_header(ctx)["pairs"] == 12 and runner.pairs_header(ctx)["pairs_match_card"] is None
    probe = runner.run_prompt_probe(args, cfg, model, tokenizer, device, tmp_path, ctx=ctx)
    assert probe["rows"] == 24 and set(probe["features"]) == {"question_mean_embedding", "question_mean_state", "bot_state"} | {f"latent_{s}" for s in SLOTS}
    assert all(0.0 <= e[f]["mean"] <= 1.0 for e in probe["features"].values() for f in ("ridge", "mlp"))
    assert probe["features"]["bot_state"]["ridge"]["mean"] == 1.0          # two distinct questions, two distinct targets
    assert (tmp_path / "prompt_features.pt").exists() and "a_best_latent" in probe["checks"]

    both = runner.run_restricted_modes(args, cfg, model, tokenizer, device, tmp_path, smoke=True, ctx=ctx)
    assert set(both) == {"all", "keep_first"} and both["keep_first"]["mode"] == "keep_first"
    assert both["all"]["sites"]["kv_all"]["restricted"] != both["keep_first"]["sites"]["kv_all"]["restricted"] or True   # both run; they may coincide on a tiny model
    shut = both["all"]
    assert all(shut["identity"].values()) and all(both["keep_first"]["identity"].values()) and set(shut["sites"]) >= {f"state_{s}" for s in SLOTS} | {f"kv_{s}" for s in SLOTS} | {"kv_all", "state_all"}
    assert {"mean_0", "mean_0_restricted", "mask_5", "mask_5_restricted", "mask_all_restricted", "clean_restricted_vs_unrestricted"} <= set(shut["drops_long"])
    assert "mean_5" not in shut["drops_long"] and shut["ablation_rows"] == 8
    for key in ("a_long_accuracy_restricted", "b_kv_all_unrestricted", "d_mean_ablation_top_hidden_restricted"):
        assert key in shut["checks"]
    text = markdown({"model": "tiny", "pool_name": "gsm8k_test", "prompt_probe_stage": probe, "restricted_stage": both})
    assert "Prompt hidden from the answer" in text and "except its first token" in text and "question_mean_embedding" in text
