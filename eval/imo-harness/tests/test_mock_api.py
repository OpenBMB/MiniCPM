import json
from pathlib import Path

import pytest
from test_contracts import engine_policy

from imo_harness._math.core import GVRMath
from imo_harness._math.parse import _parse_proof_output
from imo_harness._math.templates import (
    PROOF_GENERATION,
    PROOF_REFINEMENT_SIMPLE,
    PROOF_VERIFICATION,
)
from imo_harness.cli import defaults, load_problems, main
from imo_harness.common import request_key
from imo_harness.live import run_http
from imo_harness.mock_api import MockModel, running_mock, sampling_parameters, task_kind
from imo_harness.providers import HTTPProvider


def prompts():
    generation = PROOF_GENERATION.format(question="Prove that n(n+1) is even.")
    return {
        "G": generation,
        "V": PROOF_VERIFICATION.format(statement="Q", proof="P"),
        "R": PROOF_REFINEMENT_SIMPLE.format(instruction=generation, proofs_to_refine="P"),
    }


def test_mock_formats_task_detection_and_seeded_scores():
    model = MockModel(seed=0)
    parameters = sampling_parameters({})
    for stage, prompt in prompts().items():
        assert task_kind(prompt) == stage
        text = model.respond(prompt, stage, parameters)
        if stage == "V":
            assert text.startswith("Here is my evaluation of the solution:")
        else:
            assert text.startswith("## Solution\n")
            assert _parse_proof_output(text)["proof"]
    scores = set()
    for i in range(100):
        first = model.respond(prompts()["V"], str(i), parameters)
        assert first == MockModel(seed=0).respond(prompts()["V"], str(i), parameters)
        scores.add(
            GVRMath._normalize_verify_result(None, {"text": first, "finish_reason": "stop"})[
                "score"
            ]
        )
    assert scores == {0, 0.5, 1}
    with pytest.raises(ValueError):
        model.respond("unrecognized prompt", "bad", parameters)


@pytest.mark.parametrize("stream", [False, True])
def test_mock_protocol_roundtrip_all_stages(tmp_path, stream):
    with running_mock() as server:
        provider = HTTPProvider(
            {
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "api": "chat",
                "model": "mock-gvr",
                "mock": True,
            },
            tmp_path,
        )
        for stage, prompt in prompts().items():
            wire = {
                "model": "mock-gvr",
                "messages": [{"role": "user", "content": prompt}],
                "stream": stream,
            }
            result = provider.call(
                {"id": stage, "wire": wire, "request_key": request_key(stage, wire)}
            )
            assert result["mock"] and result["finish_reason"] == "stop"
            assert result["usage"] == {}
            if stage == "V":
                assert GVRMath._normalize_verify_result(None, result)["score"] in {0, 0.5, 1}
            else:
                assert _parse_proof_output(result["text"])["proof"]
        assert server.journal.summary()["calls"] == {"G": 1, "V": 1, "R": 1}


def test_mock_cli_refines_and_resume_is_idempotent(tmp_path):
    (tmp_path / "problems.jsonl").write_text(
        json.dumps({"problem_idx": "P1", "question": "Prove 1=1."}) + "\n"
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "problems": "problems.jsonl",
                "policy": {
                    **engine_policy(),
                    "n_proof_gen": 4,
                    "max_rounds": 2,
                    "n_verify_initial": 2,
                    "n_verify_top32_total": 3,
                    "n_verify_perfect_total": 4,
                    "n_verify_final_total": 64,
                    "solve_verify_threshold": 64,
                    "min_valid_for_ranking": 2,
                    "funnel_top32": 4,
                    "funnel_top16": 2,
                    "n_refine_source_proofs": 2,
                    "n_refine_per_proof": 2,
                },
            }
        )
    )
    output = tmp_path / "run"
    args = ["run", "--config", str(config), "--output", str(output)]
    assert main(args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "complete" and report["mock"]
    assert report["stage_calls"]["G"] == 4 and report["stage_calls"]["R"] == 4
    assert {r["round"] for r in report["rounds"]} == {1, 2}
    assert main(args) == 0
    resumed = json.loads((output / "report.json").read_text())
    assert resumed == report
    api = json.loads((output / "mock-api-report.json").read_text())
    assert api["calls"] == report["stage_calls"]
    assert api["session_calls"] == {}


@pytest.mark.parametrize(
    "provider, override, expected_rounds",
    [
        ("mock", None, 8),
        ("http", None, 8),
        ("mock", "max_rounds=2", 2),
        ("http", "max_rounds=2", 2),
    ],
)
def test_cli_round_defaults_and_overrides(tmp_path, provider, override, expected_rounds):
    policy = engine_policy()
    policy.pop("max_rounds")
    policy.update(
        n_verify_final_total=64,
        solve_verify_threshold=64,
        n_refine_source_proofs=1,
        n_refine_per_proof=1,
    )
    problems = tmp_path / "problems.jsonl"
    problems.write_text(json.dumps({"problem_idx": "P", "question": "Prove 1=1."}) + "\n")
    output = tmp_path / "run"
    with running_mock() as server:
        config = tmp_path / "config.json"
        config.write_text(json.dumps({"policy": policy}))
        provider_config = tmp_path / "provider.json"
        provider_config.write_text(
            json.dumps(
                {
                    "endpoint": {
                        "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                        "api": "chat",
                        "model": "mock-gvr",
                        "mock": True,
                        "key_env": None,
                    },
                }
            )
        )
        args = [
            "run",
            "--provider",
            provider,
            "--config",
            str(config),
            "--provider-config",
            str(provider_config),
            "--problems",
            str(problems),
            "--output",
            str(output),
        ]
        if override:
            args += ["--set", override]
        assert main(args) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["policy"]["max_rounds"] == expected_rounds
    assert {row["round"] for row in report["rounds"]} == set(range(1, expected_rounds + 1))
    assert report["stage_calls"]["G"] == 1
    assert report["stage_calls"]["R"] == expected_rounds - 1


def test_problem_input_ignores_non_question_fields(tmp_path):
    path = tmp_path / "problems.jsonl"
    path.write_text(
        json.dumps(
            {
                "problem_id": "P1",
                "question": "Q",
                "proof": "SECRET ANSWER",
                "verification_text": "SECRET SCORE",
            }
        )
        + "\n"
    )
    assert load_problems(path) == [{"problem_idx": "P1", "question": "Q"}]


def test_problem_input_preserves_original_ids_and_complete_questions():
    root = Path(__file__).resolve().parents[1]
    problems = [
        json.loads(line)
        for line in (root / "data/imo2026-problems.jsonl").read_text().splitlines()
    ]
    originals = [
        json.loads(line)
        for line in (root / "data/imo2026-final-outputs/final_outputs.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(problems) == 6
    assert problems == [
        {key: row[key] for key in ("problem_id", "question")} for row in originals
    ]


@pytest.mark.parametrize("provider", [None, "mock", "http"])
@pytest.mark.parametrize(
    "filename, proofs, rounds, concurrency",
    [
        ("proof16-r3.json", 16, 3, 16),
        ("proof128-r8.json", 128, 8, 2400),
        ("proof512-r8.json", 512, 8, 2400),
    ],
)
def test_shared_configs_load_six_actual_questions_from_any_cwd(
    tmp_path, monkeypatch, filename, provider, proofs, rounds, concurrency
):
    root = Path(__file__).resolve().parents[1]
    # Run with only the config and standalone questions, without historical outputs.
    isolated = tmp_path / "standalone"
    (isolated / "configs").mkdir(parents=True)
    (isolated / "data").mkdir()
    config_file = isolated / "configs" / filename
    config_file.write_bytes((root / "configs" / filename).read_bytes())
    (isolated / "data/imo2026-problems.jsonl").write_bytes(
        (root / "data/imo2026-problems.jsonl").read_bytes()
    )
    supplied = json.loads(config_file.read_text())
    assert set(supplied) == {"schema_version", "policy", "problems", "seed"}
    assert supplied["problems"] == "../data/imo2026-problems.jsonl"
    selected_provider = provider or "mock"
    captured = {}

    def capture(config, problems, output, recover_unknown=False):
        captured.update(config=config, problems=problems)
        return {"status": "complete", "mock": selected_provider == "mock"}

    monkeypatch.setattr("imo_harness.live.run_http", capture)
    monkeypatch.chdir(tmp_path)
    args = ["run", "--config", str(config_file), "--output", str(tmp_path / "run")]
    if provider is not None:
        args += ["--provider", provider]
    if selected_provider == "http":
        args += ["--base-url", "http://127.0.0.1:1/v1", "--model", "fixture", "--no-auth"]
    assert main(args) == 0
    assert captured["config"]["provider"] == selected_provider
    if selected_provider == "mock":
        assert captured["config"]["endpoint"]["base_url"].startswith("http://127.0.0.1:")
        assert captured["config"]["endpoint"]["model"] == "mock-gvr"
        assert captured["config"]["endpoint"]["key_env"] is None
    else:
        assert captured["config"]["endpoint"]["base_url"] == "http://127.0.0.1:1/v1"
        assert captured["config"]["endpoint"]["model"] == "fixture"
    assert captured["config"]["policy"]["api_concurrency"] == concurrency
    assert "concurrency" not in captured["config"]["endpoint"]
    assert captured["config"]["policy"] == supplied["policy"]
    assert supplied["policy"] == {
        **defaults()["policy"],
        "n_proof_gen": proofs,
        "max_rounds": rounds,
        "api_concurrency": concurrency,
    }
    actual = captured["problems"]
    assert {row["problem_idx"] for row in actual} == {f"IMO2026-P{i}" for i in range(1, 7)}
    assert all(set(row) == {"problem_idx", "question"} for row in actual)
    assert actual == load_problems(isolated / "data/imo2026-problems.jsonl")


@pytest.mark.parametrize("filename", ["proof16-r3.json", "proof128-r8.json", "proof512-r8.json"])
def test_shared_configs_require_a_configured_endpoint_for_http(tmp_path, capsys, filename):
    config = Path(__file__).resolve().parents[1] / "configs" / filename
    args = ["run", "--config", str(config), "--output", str(tmp_path / "run")]
    assert main([*args, "--provider", "http"]) == 1
    assert "base_url" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("connection_mode", ["flags", "file"])
def test_same_config_switches_from_default_mock_to_http(tmp_path, connection_mode):
    root = Path(__file__).resolve().parents[1]
    supplied = json.loads((root / "configs/proof16-r3.json").read_text())
    supplied["problems"] = str(root / "data/imo2026-problems.jsonl")
    overrides = [
        part
        for key, value in engine_policy().items()
        for part in ("--set", f"{key}={json.dumps(value)}")
    ]
    config_file = tmp_path / "shared.json"
    with running_mock() as server:
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        if connection_mode == "file":
            provider_file = tmp_path / "provider.json"
            provider_file.write_text(json.dumps({"endpoint": {
                "base_url": base_url, "model": "mock-gvr", "key_env": "UNSET_GVR_TEST_KEY"
            }}))
            connection = ["--provider-config", str(provider_file), "--no-auth"]
        else:
            connection = ["--base-url", base_url, "--model", "mock-gvr", "--no-auth"]
        original = json.dumps(supplied)
        config_file.write_text(original)
        reports = []
        for provider in ["mock", "http"]:
            output = tmp_path / provider
            args = [
                "run", "--config", str(config_file), "--output", str(output),
                *overrides, *connection,
            ]
            if provider == "http":
                args += ["--provider", "http"]
            assert main(args) == 0
            report = json.loads((output / "report.json").read_text())
            assert report["status"] == "complete"
            assert report["stage_calls"]["G"] == 6
            assert {row["problem_id"] for row in report["selections"]} == {
                f"IMO2026-P{i}" for i in range(1, 7)
            }
            assert config_file.read_text() == original
            if provider == "mock":
                assert server.journal.summary()["calls"] == {}
            else:
                assert server.journal.summary()["calls"] == {
                    stage: count for stage, count in report["stage_calls"].items() if count
                }
            reports.append(report)
        assert reports[0]["policy"] == reports[1]["policy"]


def test_no_implicit_config_or_demonstration_problem(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(["run"])
    assert error.value.code == 2
    assert "--config" in capsys.readouterr().err
    config = tmp_path / "empty.json"
    config.write_text("{}")
    assert main(["run", "--config", str(config), "--output", str(tmp_path / "run")]) == 1
    assert "Problem input is required" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
    with pytest.raises(ValueError, match="Problem input is required"):
        load_problems(None)


@pytest.mark.parametrize("command", ["replay", "mock-api", "control"])
def test_excluded_cli_commands(command):
    with pytest.raises(SystemExit) as exc:
        main([command])
    assert exc.value.code == 2


def test_http_entry_point_completed_checkpoint_is_idempotent(tmp_path):
    """The real-model entry uses local HTTP for testing and reuses completed work."""
    with running_mock() as server:
        config = {
            **defaults(),
            "provider": "http",
            "policy": engine_policy(),
            "endpoint": {
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "api": "chat",
                "model": "mock-gvr",
            },
        }
        problems = [{"problem_idx": "P", "question": "Q"}]
        resumed = run_http(config, problems, tmp_path)
        assert resumed["status"] == "complete" and resumed["mock"]
        assert resumed["stage_calls"]["G"] == 1 and resumed["stage_calls"]["V"] >= 1
        calls = server.journal.summary()["calls"]
        assert run_http(config, problems, tmp_path) == resumed
        assert server.journal.summary()["calls"] == calls
