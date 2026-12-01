"""Tests for loading generations into the blinded human eval form."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_human_eval  # noqa: E402


def test_load_generations_reads_nested_evaluate_output(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps({"run_id": "x", "results": {"grpo_completions": ["uno ", "", "dos"]}}),
        encoding="utf-8",
    )
    assert build_human_eval.load_generations(str(path), "grpo_completions") == ["uno", "dos"]


def test_load_generations_still_reads_flat_files(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"base_completions": ["a"]}), encoding="utf-8")
    assert build_human_eval.load_generations(str(path), "base_completions") == ["a"]


def test_load_generations_names_available_fields_on_miss(tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"results": {"base_completions": ["a"]}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="base_completions"):
        build_human_eval.load_generations(str(path), "grpo_completions")
