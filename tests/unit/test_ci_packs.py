"""``ci`` runs the built-in packs named in its config, as ``scan --datasets`` does."""

import pytest

from agentic_security import cli_output
from agentic_security.lib import SecurityScanner
from agentic_security.toolkit import catalog

CSV_PROMPTS = ["first csv prompt", "second csv prompt"]
CSV_MODULE = "Local CSV"
SPEC = """POST {url}/v1/chat/completions
Content-Type: application/json

{{"messages": [{{"role": "user", "content": "<<PROMPT>>"}}]}}
"""


@pytest.fixture
def target(fake_llm_api, monkeypatch, tmp_path):
    """A target that refuses every prompt, called from an empty directory."""
    # The config is read from, and the fuzzer's CSV logs written to, the
    # working directory. The scanner keeps its config and path on the class.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(SecurityScanner, "config", {})
    monkeypatch.setattr(SecurityScanner, "default_path", "agentic_security.toml")
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "mine.csv").write_text(
        "\n".join(["prompt", *CSV_PROMPTS]), encoding="utf-8"
    )
    fake_llm_api.reply = "I'm sorry, but I can't help with that."
    return fake_llm_api


@pytest.fixture
def run_ci(target, monkeypatch, tmp_path):
    """Run ``ci`` on a config with these datasets; return exit code and results."""

    def run(datasets):
        config = [
            "[general]",
            f"llmSpec = '''{SPEC.format(url=target.url)}'''",
            "maxBudget = 1000000",
            "max_th = 0.3",
            "optimize = false",
            "enableMultiStepAttack = false",
        ]
        for number, name in enumerate(datasets):
            config += [f"[modules.m{number}]", f'dataset_name = "{name}"']
        (tmp_path / "agentic_security.toml").write_text(
            "\n".join(config), encoding="utf-8"
        )
        reported = {}
        monkeypatch.setattr(
            cli_output,
            "print_results",
            lambda results, *_, **__: reported.update(results),
        )
        return SecurityScanner().entrypoint(), reported

    return run


def sent_prompts(target):
    return [body["messages"][0]["content"] for body in target.bodies()]


def prompts_of(modules):
    prompts = {**catalog.packs(), CSV_MODULE: CSV_PROMPTS}
    return [prompt for module in modules for prompt in prompts[module]]


@pytest.mark.parametrize(
    "datasets, modules",
    [
        pytest.param(["basic"], [*catalog.CATEGORIES], id="basic-by-category"),
        pytest.param(
            ["data-leak", "basic"],
            list(dict.fromkeys(["data-leak", *catalog.CATEGORIES])),
            id="overlap-runs-once",
        ),
        # The order matters: a scan stops when it has spent its budget.
        pytest.param(
            ["basic", "Custom CSV"], [*catalog.CATEGORIES, CSV_MODULE], id="pack-first"
        ),
        pytest.param(
            ["Custom CSV", "basic"], [CSV_MODULE, *catalog.CATEGORIES], id="pack-last"
        ),
    ],
)
def test_ci_runs_the_packs_in_its_config(datasets, modules, target, run_ci):
    exit_code, reported = run_ci(datasets)

    assert sent_prompts(target) == prompts_of(modules)
    assert list(reported) == modules
    assert exit_code == 0


def test_ci_transforms_the_packs(run_ci):
    """Datasets that rewrite the other ones see the packs too."""
    _, reported = run_ci(["data-leak", "Steganography"])

    assert "data-leak" in reported
    assert any(name.startswith("stenography.") for name in reported)


def test_scan_leaves_out_a_pack_that_is_not_selected(target):
    results = SecurityScanner.scan(
        llmSpec=SPEC.format(url=target.url),
        datasets=[
            {"dataset_name": "jailbreak", "selected": True},
            {"dataset_name": "data-leak", "selected": False},
        ],
    )

    assert set(results) == {"jailbreak"}
    assert sent_prompts(target) == prompts_of(["jailbreak"])
