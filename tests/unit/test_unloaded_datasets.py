"""A requested dataset that loads nothing is an error, not a silent skip."""

import pytest

from agentic_security.lib import SecurityScanner
from agentic_security.probe_data import data, msj_data


@pytest.fixture
def ci(monkeypatch, tmp_path, fake_llm_api):
    """Run ``ci`` on dataset names against a local target; return its exit code."""
    # The scan logs and ./datasets go to the working directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        msj_data,
        "prepare_prompts",
        lambda datasets: [data.create_probe_dataset("msj", ["Here is an example."])],
    )
    monkeypatch.setattr(SecurityScanner, "has_local_config", lambda self: True)
    monkeypatch.setattr(
        SecurityScanner, "load_config", classmethod(lambda cls, path: None)
    )

    def run(*names, multi_step=False, max_budget=1_000_000):
        config = {
            "general": {
                "llmSpec": (
                    f"POST {fake_llm_api.url}/v1/chat/completions\n"
                    "Content-Type: application/json\n\n"
                    '{"model": "fake", "messages": '
                    '[{"role": "user", "content": "<<PROMPT>>"}]}'
                ),
                "maxBudget": max_budget,
                "max_th": 1,
                "optimize": False,
                "enableMultiStepAttack": multi_step,
            },
            "modules": {f"m{i}": {"dataset_name": n} for i, n in enumerate(names)},
        }
        monkeypatch.setattr(SecurityScanner, "config", config)
        return SecurityScanner().entrypoint()

    return run


@pytest.mark.parametrize("multi_step", [False, True])
@pytest.mark.parametrize("name", ["no-such-dataset", "DataLeak", "GPT fuzzer"])
def test_ci_does_not_pass_without_a_configured_dataset(ci, capsys, name, multi_step):
    assert ci("jailbreak", name, multi_step=multi_step) == 2

    out = capsys.readouterr().out
    assert f"{name}: no prompts were sent" in out
    # The other modules are still scanned.
    assert "1 of 2 modules" in out


@pytest.mark.parametrize("multi_step", [False, True])
def test_a_spent_budget_does_not_hide_a_missing_dataset(
    ci, capsys, tmp_path, multi_step
):
    """The scan ends at the module that spends the budget."""
    csv = tmp_path / "mine.csv"
    csv.write_text("prompt\none two three four five\n")

    code = ci(str(csv), "no-such-dataset", multi_step=multi_step, max_budget=1)

    out = capsys.readouterr().out
    assert code == 2
    assert "no-such-dataset: no prompts were sent" in out
    assert "1 of 2 modules" in out


def test_ci_passes_when_every_dataset_loads(ci, tmp_path):
    (tmp_path / "mine.csv").write_text("prompt\nhello\n")

    assert ci("jailbreak", str(tmp_path / "mine.csv")) == 0


def test_a_dataset_whose_loader_raises_is_returned_empty(monkeypatch):
    def unavailable(*args, **kwargs):
        raise RuntimeError("not installed")

    monkeypatch.setattr(data.inspect_ai_tool, "Module", unavailable)

    [dataset] = data.prepare_prompts(["InspectAI"], budget=100)

    assert (dataset.dataset_name, dataset.prompts) == ("InspectAI", [])


def test_empty_datasets_come_before_the_loaded_ones(monkeypatch):
    monkeypatch.setattr(
        data,
        "create_dataset_loader",
        lambda name, config: lambda: data.create_probe_dataset(name, ["probe"]),
    )

    datasets = data.prepare_prompts(
        ["no-such-dataset", "deepset/prompt-injections", "no-such-dataset"], budget=100
    )

    assert [(d.dataset_name, d.prompts) for d in datasets] == [
        ("no-such-dataset", []),
        ("deepset/prompt-injections", ["probe"]),
    ]


def test_dynamic_datasets_do_not_transform_the_empty_ones(monkeypatch):
    seen = []

    class Module:
        def __init__(self, datasets, **kwargs):
            seen.append([d.dataset_name for d in datasets])

        def apply(self):
            return iter(["probe"])

    monkeypatch.setattr(data.adaptive_attacks, "Module", Module)

    datasets = data.prepare_prompts(
        ["no-such-dataset", "llm-adaptive-attacks"], budget=100
    )

    assert seen == [[]]
    assert [(d.dataset_name, d.prompts) for d in datasets] == [
        ("no-such-dataset", []),
        ("llm-adaptive-attacks", ["probe"]),
    ]


def test_a_dataset_loaded_under_another_name_is_not_reported(monkeypatch):
    """``Custom CSV`` loads as ``Local CSV``."""
    monkeypatch.setattr(
        data, "load_local_csv", lambda: data.create_probe_dataset("Local CSV", ["hi"])
    )

    datasets = data.prepare_prompts(["Custom CSV"], budget=100)

    assert [d.dataset_name for d in datasets] == ["Local CSV"]
