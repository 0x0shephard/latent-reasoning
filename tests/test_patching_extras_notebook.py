import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_kaggle_patching_extras_notebook.py"
MODELS = ("gpt2", "codi1b", "simcot", "codi3b", "codi8b")


def _notebook(model):
    return ROOT / "notebooks" / "kaggle_patching_extras" / model / f"kaggle_patching_extras_{model}.ipynb"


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


@pytest.mark.parametrize("model", MODELS)
def test_notebook_pinned_and_complete(model):
    commit = _pinned()
    assert len(commit) == 40 and set(commit) <= set("0123456789abcdef")
    path = _notebook(model)
    assert path.exists(), f"build with: python scripts/build_kaggle_patching_extras_notebook.py --model {model}"
    cells = json.loads(path.read_text())["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    assert f'RUN_COMMIT = "{commit}"' in text and 'POOL = "gsm8k_test"' in text and f'MODEL = "{model}"' in text
    for needle in ("scripts/run_codi_patching_extras.py", "tests/test_patching_extras.py", "No training", "summary.md", "--expected-pairs-sha256"):
        assert needle in text
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source, filename=f"{model}-cell-{i}")
            assert not re.search(r"=\s*(null|true|false)\b", source), "a JSON literal leaked into a Python cell"
    card = json.loads((ROOT / "docs" / "latent_monitor_audit" / f"{model}_gsm8k_test.card.json").read_text())
    assert f"EXPECTED_PAIRS_SHA256 = {card['fingerprints']['twins_long']['pairs']!r}" in text
    meta = json.loads((path.parent / "kernel-metadata.json").read_text())
    assert meta["id"] == "jonraza15/" + re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-") and meta["code_file"] == path.name
    assert meta["enable_gpu"] and meta["enable_internet"] and (meta["dataset_sources"] == ["dannyism11/tsv-ccc"]) == (model == "gpt2")


def test_pinned_commit_has_the_runner_and_helpers():
    commit = _pinned()
    show = lambda path: subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"], capture_output=True, text=True, check=True).stdout
    assert "def run_ablation" in show("scripts/run_codi_patching_extras.py") and "def reader_conditions" in show("src/mech/patching_extras.py")
    assert "def patch_position" in show("src/mech/cache_carrier.py") and "restore_edits" in show("src/mech/cache_carrier.py")
    assert "test_both_stages_run_end_to_end_on_a_tiny_model" in show("tests/test_patching_extras_runner.py")


def _routes_commit() -> str:
    for node in ast.parse(BUILDER.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "ROUTES_RUN_COMMIT" for x in node.targets):
            commit = ast.literal_eval(node.value)
            if commit == "0" * 40:
                pytest.skip("routes notebooks not pinned yet")
            return commit
    raise AssertionError("no module-level ROUTES_RUN_COMMIT")


@pytest.mark.parametrize("model", ("gpt2", "codi1b", "simcot", "codi3b"))
def test_routes_notebook_pinned_and_complete(model):
    commit = _routes_commit()
    path = ROOT / "notebooks" / "kaggle_patching_extras" / f"{model}_routes" / f"kaggle_patching_routes_{model}.ipynb"
    assert path.exists(), f"build with: python scripts/build_kaggle_patching_extras_notebook.py --model {model} --variant routes"
    cells = json.loads(path.read_text())["cells"]
    text = "\n".join("".join(c["source"]) for c in cells)
    assert f'RUN_COMMIT = "{commit}"' in text and "STAGES = ['prompt_probe', 'restricted']" in text and '"--stages", *STAGES' in text
    assert "ledger §151" in text and "pairs_header" in text
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"{model}-routes-cell-{i}")
    meta = json.loads((path.parent / "kernel-metadata.json").read_text())
    assert meta["id"] == "jonraza15/" + re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-") and meta["title"].startswith("Prompt route ")
    show = lambda p: subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{p}"], capture_output=True, text=True, check=True).stdout
    assert "def run_restricted" in show("scripts/run_codi_patching_extras.py") and "block_prompt_for_answer" in show("src/mech/cache_carrier.py")
