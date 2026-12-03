import json
from pathlib import Path

import pytest

from imo_harness.cli import main


@pytest.fixture
def strategy_args(tmp_path):
    root = Path(__file__).resolve().parents[1]
    return [
        "run", "--config", str(root / "configs/proof16-r3.json"),
        "--output", str(tmp_path / "run"),
    ]


@pytest.mark.parametrize(
    "field, value",
    [
        ("provider", "http"),
        ("endpoint", {"base_url": "http://127.0.0.1:1/v1"}),
        ("wire_defaults", {"stream": False}),
        ("output_tokens", 100),
        ("mock", {"fault": "http429"}),
    ],
)
def test_strategy_file_rejects_provider_settings(tmp_path, capsys, field, value):
    config = tmp_path / "mixed.json"
    config.write_text(json.dumps({field: value}))
    assert main(["run", "--config", str(config), "--output", str(tmp_path / "run")]) == 1
    error = capsys.readouterr().err
    assert field in error and "--provider-config" in error
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("field", ["policy", "problems", "seed", "provider"])
def test_provider_file_cannot_override_strategy(strategy_args, tmp_path, capsys, field):
    provider = tmp_path / "provider.json"
    provider.write_text(json.dumps({field: {}}))
    assert main([*strategy_args, "--provider-config", str(provider)]) == 1
    error = capsys.readouterr().err
    assert field in error and "GVR settings belong in --config" in error
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "value, message",
    [
        ([], "JSON object"),
        ({"endpoint": []}, "endpoint must be an object"),
        ({"wire_defaults": []}, "wire_defaults must be an object"),
        ({"mock": []}, "mock must be an object"),
        ({"output_tokens": 0}, "output_tokens must be a positive integer"),
    ],
)
def test_invalid_provider_file_is_rejected_before_run(
    strategy_args, tmp_path, capsys, value, message
):
    provider = tmp_path / "provider.json"
    provider.write_text(json.dumps(value))
    assert main([*strategy_args, "--provider-config", str(provider)]) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "auth_args, key_env",
    [([], "FILE_KEY"), (["--key-env", "CLI_KEY"], "CLI_KEY"), (["--no-auth"], None)],
)
def test_connection_flags_override_provider_file_without_changing_policy(
    strategy_args, tmp_path, monkeypatch, auth_args, key_env
):
    settings = {
        "endpoint": {
            "base_url": "http://127.0.0.1:2/v1",
            "model": "from-file",
            "api": "chat",
            "key_env": "FILE_KEY",
            "connect_timeout": 5,
            "read_timeout": 7,
            "max_attempts": 2,
        },
        "wire_defaults": {"stream": False},
    }
    provider = tmp_path / "provider.json"
    provider.write_text(json.dumps(settings))
    captured = {}

    def capture(config, problems, output, recover_unknown=False):
        captured.update(config)
        return {"status": "complete"}

    monkeypatch.setattr("imo_harness.live.run_http", capture)
    assert main([
        *strategy_args, "--provider", "http", "--provider-config", str(provider),
        "--base-url", "http://127.0.0.1:1/v1", "--model", "from-cli", *auth_args,
    ]) == 0
    assert captured["endpoint"] == {
        **settings["endpoint"], "base_url": "http://127.0.0.1:1/v1",
        "model": "from-cli", "key_env": key_env,
    }
    assert captured["wire_defaults"] == {"stream": False}
    original = json.loads(Path(strategy_args[2]).read_text())
    assert captured["policy"] == original["policy"]
    assert json.loads(provider.read_text()) == settings


def test_http_flags_use_default_key_environment(strategy_args, monkeypatch):
    captured = {}

    def capture(config, problems, output, recover_unknown=False):
        captured.update(config)
        return {"status": "complete"}

    monkeypatch.setattr("imo_harness.live.run_http", capture)
    assert main([
        *strategy_args, "--provider", "http", "--base-url", "http://127.0.0.1:1/v1",
        "--model", "fixture",
    ]) == 0
    assert captured["endpoint"]["key_env"] == "MODEL_API_KEY"
    assert captured["endpoint"]["api"] == "chat"


@pytest.mark.parametrize(
    "connection_args, missing",
    [(["--base-url", "http://127.0.0.1:1/v1"], "model"), (["--model", "fixture"], "base_url")],
)
def test_missing_http_connection_setting_has_actionable_error(
    strategy_args, tmp_path, capsys, connection_args, missing
):
    assert main([*strategy_args, "--provider", "http", *connection_args]) == 1
    error = capsys.readouterr().err
    assert f"endpoint.{missing}" in error and "--provider-config" in error
    assert not (tmp_path / "run").exists()


def test_mock_fault_options_are_separate_and_rejected_for_http(
    strategy_args, tmp_path, capsys, monkeypatch
):
    provider = tmp_path / "provider.json"
    options = {"fault": "http429", "fault_first_attempts": 1}
    provider.write_text(json.dumps({"mock": options}))
    captured = {}

    def capture(config, problems, output, recover_unknown=False):
        captured.update(config)
        return {"status": "complete"}

    monkeypatch.setattr("imo_harness.live.run_http", capture)
    args = [*strategy_args, "--provider-config", str(provider)]
    assert main(args) == 0
    assert captured["mock"] == options
    assert main([*args, "--provider", "http"]) == 1
    assert "mock options require --provider mock" in capsys.readouterr().err


def test_no_auth_and_key_environment_are_mutually_exclusive(strategy_args):
    with pytest.raises(SystemExit) as error:
        main([*strategy_args, "--no-auth", "--key-env", "MODEL_API_KEY"])
    assert error.value.code == 2
