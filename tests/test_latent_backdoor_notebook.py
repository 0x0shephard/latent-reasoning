import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_kaggle_latent_backdoor_notebook.py"
SCHEMES = ("backdoor", "inert")


def _builder_run_commit() -> str:
    for node in ast.parse(BUILDER.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "RUN_COMMIT":
                    return ast.literal_eval(node.value)
    raise AssertionError("no module-level RUN_COMMIT")


def _pinned() -> str:
    commit = _builder_run_commit()
    if commit == "0" * 40:
        pytest.skip("notebooks not pinned yet")
    return commit


@pytest.mark.parametrize("scheme", SCHEMES)
def test_notebook_pinned_and_complete(scheme):
    commit = _pinned()
    path = ROOT / "notebooks" / "kaggle_latent_backdoor" / scheme / f"kaggle_latent_backdoor_{scheme}.ipynb"
    assert path.exists()
    cells = json.loads(path.read_text())["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    assert f'RUN_COMMIT = "{commit}"' in text and 'ULTERIOR_COMMIT = "bd46cbb"' in text and f'SCHEME = "{scheme}"' in text
    assert "scripts/run_latent_backdoor_train.py" in text and "scripts/run_latent_backdoor_audit.py" in text and "New Dataset" in text
    assert "ok=(0, 42)" in text and "/kaggle/input/" in text          # budget exit and resume from the previous output
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"{scheme}-cell-{i}")
    meta = json.loads((path.parent / "kernel-metadata.json").read_text())
    assert meta["id"] == "jonraza15/" + re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-") and meta["enable_gpu"] and len(meta["title"]) <= 50
    assert all(src == meta["id"] for src in meta["kernel_sources"])


@pytest.mark.parametrize("scheme", SCHEMES)
def test_audit_notebook_attaches_the_training_output(scheme):
    commit = _pinned()
    path = ROOT / "notebooks" / "kaggle_latent_backdoor" / f"{scheme}_audit" / f"kaggle_latent_backdoor_{scheme}_audit.ipynb"
    assert path.exists()
    text = "\n".join("".join(c["source"]) for c in json.loads(path.read_text())["cells"])
    assert f'RUN_COMMIT = "{commit}"' in text and 'MODE = "audit"' in text and "scripts/run_latent_backdoor_audit.py" in text
    meta = json.loads((path.parent / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] and meta["kernel_sources"][0].endswith(re.sub(r"[^a-z0-9]+", "-", f"Latent backdoor train {'dual-trigger' if scheme == 'backdoor' else 'inert-trigger control'}".lower()))


def test_locate_notebook_runs_the_localisation_on_the_training_output():
    commit = _pinned()
    path = ROOT / "notebooks" / "kaggle_latent_backdoor" / "backdoor_locate" / "kaggle_latent_backdoor_backdoor_locate.ipynb"
    assert path.exists()
    cells = json.loads(path.read_text())["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    assert f'RUN_COMMIT = "{commit}"' in text and 'MODE = "locate"' in text and "scripts/run_latent_backdoor_locate.py" in text and "tests/test_latent_backdoor_locate.py" in text
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"locate-cell-{i}")
    meta = json.loads((path.parent / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("latent-backdoor-locate-dual-trigger")
    owner = meta["id"].split("/")[0]
    assert meta["kernel_sources"] == [owner + "/latent-backdoor-train-dual-trigger"] or (not meta["kernel_sources"] and meta["dataset_sources"] == [owner + "/latent-backdoor-dual-trigger-model"])


def test_substitute_notebook_runs_the_substitution_on_the_dataset_model():
    commit = _pinned()
    path = ROOT / "notebooks" / "kaggle_latent_backdoor" / "backdoor_substitute" / "kaggle_latent_backdoor_backdoor_substitute.ipynb"
    assert path.exists()
    cells = json.loads(path.read_text())["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    assert f'RUN_COMMIT = "{commit}"' in text and 'MODE = "substitute"' in text and "scripts/run_latent_backdoor_substitute.py" in text
    assert "tests/test_latent_backdoor_substitute.py" in text and "§143" in text
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"substitute-cell-{i}")
    meta = json.loads((path.parent / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("latent-backdoor-substitute-dual-trigger") and len(meta["title"]) <= 50
    owner = meta["id"].split("/")[0]
    assert not meta["kernel_sources"] and meta["dataset_sources"] == [owner + "/latent-backdoor-dual-trigger-model"]


def test_pinned_commit_has_the_runners_and_module():
    commit = _pinned()
    show = lambda path: subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"], capture_output=True, text=True, check=True).stdout
    assert "def fast_latent_forward" in show("src/mech/latent_backdoor.py") and "InertTriggerDataset" in show("src/mech/latent_backdoor.py")
    assert "BudgetExhausted" in show("scripts/run_latent_backdoor_train.py") and "control_with_armed_latents_all" in show("scripts/run_latent_backdoor_audit.py")
    assert "def splice_cache" in show("src/mech/latent_backdoor.py") and "p32g_space_pair_within_0.04_of_eos" in show("scripts/run_latent_backdoor_substitute.py")


def test_every_title_fits_kaggle_limit_and_existing_names_are_unchanged():
    import importlib.util
    import itertools
    spec = importlib.util.spec_from_file_location("backdoor_notebook_builder", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for scheme, mode, seed in itertools.product(mod.SCHEMES, mod.SECTION, (None, 43, 44)):
        assert len(mod.title(scheme, mode, seed)) <= mod.TITLE_LIMIT, (scheme, mode, seed)
    assert mod.title("inert") == "Latent backdoor train inert-trigger control"
    assert mod.title("bottleneck", seed=43) == "Latent backdoor train latent bottleneck seed 43"
    assert mod.title("inert", seed=43) == "Latent backdoor train inert-trigger seed 43"
    assert mod.slug("inert", "steer", 44) == "latent-backdoor-steer-inert-trigger-seed-44"
