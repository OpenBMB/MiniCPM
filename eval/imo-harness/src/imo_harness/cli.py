"""CLI with separate GVR strategy and provider settings."""

from __future__ import annotations

import argparse
import json
import math
import sys
from importlib.resources import files
from pathlib import Path

from .common import atomic_json, canonical, read_json


def defaults():
    return json.loads(files("imo_harness").joinpath("resources/default.json").read_text())


def provider_settings(args):
    settings = {}
    if args.provider_config:
        settings = read_json(args.provider_config)
        if not isinstance(settings, dict):
            raise ValueError("--provider-config must contain a JSON object")
        unknown = set(settings) - {"endpoint", "wire_defaults", "output_tokens", "mock"}
        if unknown:
            raise ValueError(
                "Unexpected fields in --provider-config: " + ", ".join(sorted(unknown))
                + "; GVR settings belong in --config"
            )
    for name in ("endpoint", "wire_defaults", "mock"):
        if name in settings and not isinstance(settings[name], dict):
            raise ValueError(name + " must be an object in --provider-config")
    if "output_tokens" in settings and (
        type(settings["output_tokens"]) is not int or settings["output_tokens"] < 1
    ):
        raise ValueError("output_tokens must be a positive integer")
    endpoint = {"api": "chat", "key_env": "MODEL_API_KEY", **settings.get("endpoint", {})}
    for name in ("base_url", "model", "key_env"):
        value = getattr(args, name)
        if value is not None:
            endpoint[name] = value
    if args.no_auth:
        endpoint["key_env"] = None
    if "concurrency" in endpoint:
        raise ValueError("endpoint.concurrency was removed; use policy.api_concurrency")
    if args.provider == "http" and settings.get("mock"):
        raise ValueError("mock options require --provider mock")
    if args.provider == "http":
        for name, option in (("base_url", "--base-url"), ("model", "--model")):
            if not isinstance(endpoint.get(name), str) or not endpoint[name].strip():
                raise ValueError(
                    f"HTTP requires endpoint.{name}; use {option} or --provider-config"
                )
    return {**settings, "endpoint": endpoint}


def policy_overrides(values):
    result = {}
    known = defaults()["policy"]
    for value in values:
        key, sep, raw = value.partition("=")
        if not sep or key not in known:
            raise ValueError("Expected a known policy key=value")
        result[key] = json.loads(raw)
    validate_policy({**known, **result})
    return result


def validate_policy(policy):
    base = defaults()["policy"]
    if set(policy) - set(base):
        raise ValueError("Unknown policy fields")
    for key, default in base.items():
        value = policy[key]
        if isinstance(default, int):
            if type(value) is not int:
                raise ValueError(key + " must be an integer")
            if key not in {"top_k"} and value < 1:
                raise ValueError(key + " must be positive")
        elif isinstance(default, float):
            if type(value) not in {float, int} or not math.isfinite(value):
                raise ValueError(key + " must be finite")
        elif not isinstance(value, str):
            raise ValueError(key + " must be text")
    if policy["prompt_style"] != "long":
        raise ValueError("Unsupported prompt_style")
    if policy["gen_replenish"] != "off":
        raise ValueError("Unsupported gen_replenish")
    totals = [
        policy[k]
        for k in [
            "n_verify_initial",
            "n_verify_top32_total",
            "n_verify_perfect_total",
            "n_verify_final_total",
        ]
    ]
    if totals != sorted(totals):
        raise ValueError("Verification totals must be nondecreasing")
    if totals[-1] < policy["solve_verify_threshold"]:
        raise ValueError("Final verification total must cover solve threshold")
    if not 0 < policy["top_p"] <= 1 or policy["temperature"] < 0:
        raise ValueError("Invalid sampling parameters")
    if not 0 <= policy["max_tail_repetition"] <= 1:
        raise ValueError("max_tail_repetition must be between 0 and 1")
    if policy["funnel_top16"] > policy["funnel_top32"]:
        raise ValueError("funnel_top16 cannot exceed funnel_top32")


def summary(report):
    if isinstance(report, list):
        return [summary(x) for x in report]
    if isinstance(report, dict):
        return {
            k: summary(v)
            for k, v in report.items()
            if k not in {"proof", "question", "content", "reasoning"}
        }
    return report


def load_problems(path):
    if path is None:
        raise ValueError("Problem input is required via configuration or --problems")
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            source = json.loads(line)
            if not isinstance(source, dict):
                raise ValueError("Each problem line must be a JSON object")
            # Reuse problem_id/question fields; accept the existing problem_idx alias.
            row = {
                "problem_idx": source.get("problem_idx", source.get("problem_id")),
                "question": source.get("question"),
            }
            if any(not isinstance(v, str) or not v.strip() for v in row.values()):
                raise ValueError(
                    "Each problem needs a nonempty problem_idx/problem_id and question"
                )
            rows.append(row)
    if not rows or len({p["problem_idx"] for p in rows}) != len(rows):
        raise ValueError("Problems must have unique IDs")
    return rows


def parser():
    p = argparse.ArgumentParser(
        prog="imo-harness", description="Proof512 GVR via HTTP or a local synthetic API"
    )
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--provider", choices=["mock", "http"], default="mock")
    run.add_argument("--config", required=True, help="Shared GVR strategy and problem configuration")
    run.add_argument("--provider-config", help="Optional provider/transport JSON, separate from GVR")
    run.add_argument("--base-url", help="HTTP API base URL; overrides provider configuration")
    run.add_argument("--model", help="HTTP model identifier; overrides provider configuration")
    auth = run.add_mutually_exclusive_group()
    auth.add_argument("--key-env", help="API-key environment variable name (default: MODEL_API_KEY)")
    auth.add_argument("--no-auth", action="store_true", help="HTTP endpoint requires no API key")
    run.add_argument("--problems", help="Problem JSONL with problem_id (or problem_idx) and question")
    run.add_argument("--output", default="outputs/run")
    run.add_argument("--set", action="append", default=[], metavar="POLICY=JSON")
    run.add_argument("--seed", type=int)
    run.add_argument("--mock-port", type=int, default=0)
    run.add_argument("--recover-unknown", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        from .live import run_http

        config = defaults()
        supplied = read_json(args.config)
        if not isinstance(supplied, dict):
            raise ValueError("Configuration file must contain an object")
        unknown = set(supplied) - {"schema_version", "policy", "problems", "seed", "run_id"}
        if unknown:
            raise ValueError(
                "Unexpected fields in --config: " + ", ".join(sorted(unknown))
                + "; use --provider for execution mode and --provider-config for provider settings"
            )
        if not isinstance(supplied.get("policy", {}), dict):
            raise ValueError("policy must be an object")
        config.update({k: v for k, v in supplied.items() if k != "policy"})
        config["policy"].update(supplied.get("policy", {}))
        config["policy"].update(policy_overrides(args.set))
        validate_policy(config["policy"])
        config["provider"] = args.provider
        if args.seed is not None:
            config["seed"] = args.seed
        if type(config["seed"]) is not int:
            raise ValueError("seed must be an integer")
        problem_path = args.problems
        if problem_path is None and "problems" in supplied:
            if not isinstance(supplied["problems"], str) or not supplied["problems"].strip():
                raise ValueError("problems must be a nonempty file path")
            problem_path = Path(args.config).resolve().parent / supplied["problems"]
        config.update(provider_settings(args))
        problems = load_problems(problem_path)
        if args.provider == "mock":
            from .mock_api import running_mock

            # Persist the loopback address so a resumed run retains its transport identity.
            record = Path(args.output) / "mock-server.json"
            old = read_json(record)
            if old and old["seed"] != config["seed"]:
                raise ValueError("Mock seed changed; choose a new output directory")
            if old and args.mock_port not in (0, old["port"]):
                raise ValueError("Mock port changed; choose a new output directory")
            port = old["port"] if old else args.mock_port
            with running_mock(
                config["seed"], port, output=args.output, options=config.get("mock", {})
            ) as server:
                port = server.server_port
                atomic_json(record, {"port": port, "seed": config["seed"]})
                config["endpoint"] = {
                    **config.get("endpoint", {}),
                    "base_url": f"http://127.0.0.1:{port}/v1",
                    "model": "mock-gvr",
                    "mock": True,
                    "key_env": None,
                }
                print(
                    f"Running synthetic mock over local HTTP: {len(problems)} problems, "
                    f"{config['policy']['n_proof_gen']} initial proofs/problem, "
                    f"up to {config['policy']['max_rounds']} rounds.",
                    file=sys.stderr,
                    flush=True,
                )
                report = run_http(config, problems, args.output, args.recover_unknown)
        else:
            report = run_http(config, problems, args.output, args.recover_unknown)
        print(canonical(summary(report)))
        return 0 if report["status"] == "complete" else 1
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(canonical({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1
