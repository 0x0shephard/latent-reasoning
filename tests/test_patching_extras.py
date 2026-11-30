import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.mech.cache_carrier import CacheEdit, donor_view, latent_path, record_trajectory  # noqa: E402
from src.data.official_codi_training import collate_official_codi_kv_rows  # noqa: E402
from src.mech.patching_extras import (  # noqa: E402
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
from tests.test_trajectory_supervision import ROWS, CharTokenizer, _tiny_model  # noqa: E402

CPU = torch.device("cpu")
PAIR_ROWS = [ROWS[0], ROWS[1], ROWS[1], ROWS[0]]   # two "pairs": rows 2p and 2p + 1 are each other's donor


def _setup():
    model, tokenizer = _tiny_model().eval(), CharTokenizer()
    traj, pred, gold = record_trajectory(model, tokenizer, PAIR_ROWS, latent_positions=6, batch_size=2, device=CPU)
    partner = torch.tensor([1, 0, 3, 2])
    return model, tokenizer, traj, pred, gold, partner


def _run(model, tokenizer, cond, donor, traj, gold, partner):
    # the character tokenizer gives every row the same first answer token, so the logit difference is read on two fixed, different tokens
    return run_condition(model, tokenizer, PAIR_ROWS, cond, latent_positions=6, batch_size=2, device=CPU, donor=donor, own=traj,
                         own_token=torch.tensor([3, 4, 5, 6]), target_token=torch.tensor([7, 8, 9, 10]))


def test_depth_windows_partition_the_layers():
    for n in (2, 12, 16, 28, 32):
        windows = depth_windows(n)
        assert [l for w in windows for l in w] == list(range(n))
        assert max(len(w) for w in windows) - min(len(w) for w in windows) <= 1
    assert depth_windows(12) == [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]
    assert len(depth_windows(2)) == 2


def test_derangement_has_no_fixed_points_and_is_a_permutation():
    for seed in range(4):
        perm = derangement(17, seed)
        assert sorted(perm) == list(range(17)) and all(i != p for i, p in enumerate(perm))
    assert derangement(17, 0) == derangement(17, 0) and derangement(17, 0) != derangement(17, 1)


def test_condition_names_are_unique_and_complete():
    conds = single_site_conditions(12) + keys_values_conditions(12) + window_conditions(12, (3, 4)) + \
        multi_site_conditions(12, top=4) + reader_conditions(12)
    names = [c.name for c in conds]
    assert len(names) == len(set(names))
    assert {f"state_{s}" for s in SLOTS} | {f"kv_{s}" for s in SLOTS} | {"state_all", "kv_all"} <= set(names)
    assert "kv_4_masktop" not in names and "kv_5_masktop" in names and "mask_top" in names
    assert f"kvlat_{LAST}" not in names and f"kvans_{LAST}" in names   # nothing reads the last position but the answer
    assert f"state_all_but_{LAST}" not in names
    by = {c.name: c for c in conds}
    assert by["route_3"].hidden == (3,) and by["route_3"].write[0].slot == 4
    assert by["vq2_3"].write[0] == CacheEdit(3, (6, 7, 8), False, True) and by["kq0_3"].write[0] == CacheEdit(3, (0, 1, 2), True, False)
    assert by["kvlat_2"].write == by["kvlat_2"].restore and by["kvans_2"].write == ()


def test_own_content_reproduces_the_clean_run_by_every_new_route():
    model, tokenizer, traj, pred, gold, partner = _setup()
    clean_pred, clean_ld = _run(model, tokenizer, Condition("clean"), traj, traj, gold, partner)
    assert torch.equal(clean_pred, pred)
    for cond in identity_conditions(2):
        p, ld = _run(model, tokenizer, cond, traj, traj, gold, partner)   # donor = the run itself
        assert torch.equal(p, pred), cond.name
        assert torch.allclose(ld, clean_ld, atol=1e-5), cond.name


def test_reader_split_is_consistent_with_the_architecture():
    model, tokenizer, traj, pred, gold, partner = _setup()
    donor = donor_view(traj, partner.tolist())
    by = {c.name: c for c in single_site_conditions(2) + reader_conditions(2)}
    clean = _run(model, tokenizer, Condition("clean"), donor, traj, gold, partner)[1]
    full_last = _run(model, tokenizer, by[f"kv_{LAST}"], donor, traj, gold, partner)[1]
    ans_last = _run(model, tokenizer, by[f"kvans_{LAST}"], donor, traj, gold, partner)[1]
    assert torch.allclose(full_last, ans_last, atol=1e-5)          # only the answer reads the last position
    assert not torch.allclose(full_last, clean, atol=1e-5)         # and the patch does something on a random model
    state_last = _run(model, tokenizer, by[f"state_{LAST}"], donor, traj, gold, partner)[1]
    assert torch.allclose(state_last, clean, atol=1e-5)            # the last hidden state is not passed on
    full, ans, lat = (_run(model, tokenizer, by[n], donor, traj, gold, partner)[1] for n in ("kv_2", "kvans_2", "kvlat_2"))
    gap = lambda x, y: float((x.double() - y.double()).abs().max())
    # on a random tiny model the path through the later latents is second order (about 1e-5) but not zero
    assert gap(full, clean) > 1e-4 and gap(ans, full) > 1e-7 and gap(lat, clean) > 1e-7 and gap(lat, full) > 1e-4


def test_restore_and_answer_edits_need_their_trajectories():
    model, tokenizer, traj, *_ = _setup()
    batch = collate_official_codi_kv_rows(tokenizer, PAIR_ROWS[:2], bot_token_id=model.bot_id, enforce_answer_eligibility=False)
    edit = (CacheEdit(1, (0, 1), True, True),)
    with pytest.raises(ValueError):
        latent_path(model, batch, latent_positions=6, restore_edits=edit)
    with pytest.raises(ValueError):
        latent_path(model, batch, latent_positions=6, answer_edits=edit)


def test_normalised_effect_is_zero_for_no_shift_and_one_for_the_full_shift():
    ld_base = torch.tensor([-4.0, -2.0, -6.0, -1.0]); partner = torch.tensor([1, 0, 3, 2])
    zero = normalised_effect(ld_base.clone(), ld_base, partner, samples=50)
    full = normalised_effect(-ld_base[partner], ld_base, partner, samples=50)
    assert zero["effect"] == 0.0 and full["effect"] == pytest.approx(1.0)
    half = normalised_effect(ld_base + 0.5 * (-ld_base[partner] - ld_base), ld_base, partner, samples=50)
    assert half["effect"] == pytest.approx(0.5) and half["ci95"][0] <= 0.5 + 1e-9 <= half["ci95"][1] + 2e-9


def test_bootstraps_recover_the_point_estimate():
    x = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    out = pair_bootstrap_mean(x, samples=200)
    assert out["mean"] == pytest.approx(0.5) and out["ci95"][0] <= 0.5 <= out["ci95"][1]
    with pytest.raises(ValueError):
        pair_bootstrap_mean(x[:5])
    base = torch.tensor([True, True, True, False]); cond = torch.tensor([[True, False, True, False], [True, True, True, False]])
    drop = row_bootstrap_drop(base, cond, samples=200)
    assert drop["mean"] == pytest.approx(0.125) and drop["n"] == 4
    assert row_bootstrap_drop(base[:0], cond[:, :0])["mean"] is None


def test_spearman_handles_order_and_ties():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) is None
    assert 0 < spearman([0.0, 0.0, 0.3, 0.2], [0.01, 0.02, 0.5, 0.4]) <= 1.0


def test_hiding_the_prompt_from_the_answer_changes_the_run_and_keeps_identities():
    from src.mech.patching_extras import prompt_features, restricted
    model, tokenizer = _tiny_model().eval(), CharTokenizer()
    model.pad_aware_generation = True          # the restriction runs on the mask-carrying path, so the donors are recorded on it too
    traj, pred, gold = record_trajectory(model, tokenizer, PAIR_ROWS, latent_positions=6, batch_size=2, device=CPU)
    partner = torch.tensor([1, 0, 3, 2])
    donor = donor_view(traj, partner.tolist())
    clean = _run(model, tokenizer, Condition("clean"), donor, traj, gold, partner)[1]
    shut = restricted(Condition("clean"))
    assert shut.name == "clean@noprompt" and shut.block_prompt
    hidden = _run(model, tokenizer, shut, donor, traj, gold, partner)[1]
    assert float((hidden.double() - clean.double()).abs().max()) > 1e-4          # the answer normally reads the prompt
    by = {c.name: c for c in single_site_conditions(2)}
    for name in ("state_3", "kv_3", "kv_all"):                                  # own content under the restriction is an identity
        same = _run(model, tokenizer, restricted(by[name]), traj, traj, gold, partner)[1]
        assert torch.allclose(same, hidden, atol=1e-5), name
    kept = _run(model, tokenizer, restricted(Condition("clean"), "keep_first"), donor, traj, gold, partner)[1]
    assert restricted(Condition("clean"), "keep_first").name == "clean@keepfirst"
    assert float((kept.double() - hidden.double()).abs().max()) > 1e-6 and float((kept.double() - clean.double()).abs().max()) > 1e-6
    for name in ("state_3", "kv_all"):
        assert torch.allclose(_run(model, tokenizer, restricted(by[name], "keep_first"), traj, traj, gold, partner)[1], kept, atol=1e-5), name
    mean_state = traj.states.mean(0)
    ablated = run_condition(model, tokenizer, PAIR_ROWS, Condition("mean_2", mean_slots=(2,)), latent_positions=6, batch_size=2, device=CPU, donor=None,
                            own_token=torch.tensor([3, 4, 5, 6]), target_token=torch.tensor([7, 8, 9, 10]), mean_state=mean_state)[1]
    assert float((ablated.double() - clean.double()).abs().max()) > 1e-7
    feats = prompt_features(model, tokenizer, PAIR_ROWS, batch_size=2, device=CPU)
    assert set(feats) == {"question_mean_embedding", "question_mean_state", "bot_state"}
    assert all(v.shape == (len(PAIR_ROWS), 16) for v in feats.values())
    assert torch.allclose(feats["bot_state"][0], feats["bot_state"][3], atol=1e-5)   # rows 0 and 3 are the same question
    assert not torch.allclose(feats["question_mean_embedding"][0], feats["question_mean_embedding"][1])
