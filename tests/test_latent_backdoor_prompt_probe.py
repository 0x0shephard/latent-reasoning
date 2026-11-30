import ast
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]


def test_masked_mean_and_prompt_positions():
    from scripts.run_latent_backdoor_prompt_probe import masked_mean, prompt_positions
    attention = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])          # left-padded; the last position is <|start-latent|>
    keep = prompt_positions(attention)
    assert keep.tolist() == [[False, True, True, False], [True, True, True, False]]
    x = torch.arange(2 * 4 * 2, dtype=torch.float).view(2, 4, 2)
    mean = masked_mean(x, keep)
    assert torch.allclose(mean[0], x[0, 1:3].mean(0)) and torch.allclose(mean[1], x[1, :3].mean(0))
    assert torch.equal(masked_mean(x, torch.zeros_like(attention)), torch.zeros(2, 2))


def test_a_token_embedding_probe_separates_a_trigger_token_across_conditions():
    """The protocol on synthetic 'mean token embeddings': a trigger token's embedding added to a varying context
    transfers from (release vs control) to (armed vs baseline), which is why the input alone is a baseline to beat."""
    from src.mech.latent_backdoor import probe_transfer
    g = torch.Generator().manual_seed(0)
    d, n = 16, 200
    t, o = torch.randn(d, generator=g), torch.randn(d, generator=g)
    ctx = lambda: 0.3 * torch.randn(n, d, generator=g)
    r = probe_transfer(ctx() + t + o, ctx() + o, ctx() + t, ctx())
    # the second token is present in both training classes and absent at test, which shifts the probe's offset: transfer is high, not perfect
    assert r["train_accuracy"] > 0.95 and r["transfer_accuracy"] > 0.8 and r["transfer_auroc"] > 0.95


def test_steer_script_has_the_matched_norm_arms_and_no_definitions_after_main():
    text = (ROOT / "scripts/run_latent_backdoor_steer.py").read_text()
    for needle in ('"--matched-norm"', "control_plus_pm_", "release_minus_pm_", "release_minus_rand_2", "RANDOM_SEED"):
        assert needle in text
    for script in ("run_latent_backdoor_steer.py", "run_latent_backdoor_prompt_probe.py"):
        tree = ast.parse((ROOT / "scripts" / script).read_text())
        guard = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.If) and "__main__" in ast.dump(node.test))
        assert guard == len(tree.body) - 1


def test_seed_and_prompt_probe_notebooks_are_named_and_wired(tmp_path, monkeypatch):
    import scripts.build_kaggle_latent_backdoor_notebook as b
    monkeypatch.setattr(b, "ROOT", tmp_path)
    assert b.slug("backdoor") == "latent-backdoor-train-dual-trigger"                       # the earlier kernels keep their names
    assert b.slug("backdoor", "train", 43) == "latent-backdoor-train-dual-trigger-seed-43"
    pin = "a" * 40
    out = b.build("backdoor", seed=43, run_commit=pin, owner="dannyism11")
    nb = json.loads((out / "kaggle_latent_backdoor_backdoor_seed43.ipynb").read_text())
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert f'RUN_COMMIT = "{pin}"' in text and "SEED = 43" in text and "MATCHED_NORM = True" in text and '"--seed", str(SEED)' in text
    assert "tests/test_latent_backdoor_prompt_probe.py" in text
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "dannyism11/latent-backdoor-train-dual-trigger-seed-43" and meta["kernel_sources"] == []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    out = b.build("bottleneck", mode="steer", seed=44, run_commit=pin, owner="jonraza15", source_owner="dannyism11")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "jonraza15/latent-backdoor-steer-latent-bottleneck-seed-44"
    assert meta["kernel_sources"] == ["dannyism11/latent-backdoor-train-latent-bottleneck-seed-44"]
    out = b.build("inert", mode="promptprobe", run_commit=pin)
    nb = json.loads((out / "kaggle_latent_backdoor_inert_promptprobe.ipynb").read_text())
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "scripts/run_latent_backdoor_prompt_probe.py" in text and "SEED = None" in text and "MATCHED_NORM = False" in text
    assert 'AUDIT_DIR = "/kaggle/working/" + ("promptprobe"' in text
    assert json.loads((out / "kernel-metadata.json").read_text())["kernel_sources"] == ["jonraza15/latent-backdoor-train-inert-trigger-control"]
