"""Smoke tests for entry points and small modules that had zero coverage.

These guard the public surface a new user touches first: the CLI parser,
``--version``, config loading and JSON log output. They intentionally do
not start training, a dashboard, or any network call.
"""
from __future__ import annotations

import json

import pytest

from application.cli import build_parser, main
from domain.engines import SUPPORTED_DEVICE, SUPPORTED_RUNTIME
from domain.models import VERSION
from domain.safety import SAFE_PRECISIONS, SAFE_ZERO_STAGES
from infrastructure.logging import configure_logging, print_json
from infrastructure.settings import load_config


def test_cli_parser_defaults_and_overrides():
    args = build_parser().parse_args([])
    assert args.precision in SAFE_PRECISIONS
    assert args.sequence_length == 256
    assert args.dashboard is None

    args = build_parser().parse_args(
        ["--steps", "10", "--precision", "bf16", "--dashboard", "--json-logs"]
    )
    assert args.steps == 10
    assert args.precision == "bf16"
    assert args.dashboard == 8089
    assert args.json_logs is True


def test_cli_parser_rejects_unknown_precision():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--precision", "int8"])


def test_cli_version_flag_prints_and_returns(capsys):
    main(["--version"])
    assert capsys.readouterr().out.strip() == VERSION


def test_load_config_missing_file_returns_empty(tmp_path):
    assert load_config(str(tmp_path / "does-not-exist.yaml")) == {}


def test_load_config_reads_yaml(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("training:\n  steps: 42\n", encoding="utf-8")
    assert load_config(str(cfg)) == {"training": {"steps": 42}}


def test_print_json_emits_valid_json(capsys):
    configure_logging(json_logs=True)
    print_json({"status": "ok", "steps": 3})
    assert json.loads(capsys.readouterr().out) == {"status": "ok", "steps": 3}


def test_domain_constants_are_consistent():
    assert SUPPORTED_RUNTIME == "deepspeed"
    assert SUPPORTED_DEVICE == "cuda"
    assert SAFE_PRECISIONS == {"fp32", "fp16", "bf16"}
    assert 0 in SAFE_ZERO_STAGES
