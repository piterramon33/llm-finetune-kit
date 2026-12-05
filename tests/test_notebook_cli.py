"""The Colab notebook must only call CLI commands that exist, with arguments the CLI accepts."""

from __future__ import annotations

import json
import shlex

import pytest

from ftkit.cli import build_parser

from .conftest import ROOT

NOTEBOOK = ROOT / "notebooks" / "train_colab.ipynb"
SUBSTITUTIONS = {"{CONFIG}": "configs/smoke.yaml", "{JUDGE_FLAG}": "--no-judge"}


def notebook_cli_commands() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    commands = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for line in "".join(cell["source"]).splitlines():
            if line.strip().startswith("!ftkit "):
                cmd = line.strip()[1:]
                for key, value in SUBSTITUTIONS.items():
                    cmd = cmd.replace(key, value)
                commands.append(cmd)
    return commands


def test_notebook_is_valid_json_with_outputs_cleared() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_covers_every_pipeline_stage() -> None:
    used = {shlex.split(c)[1] for c in notebook_cli_commands()}
    assert {"prep", "train", "eval", "export", "card", "demo"} <= used


@pytest.mark.parametrize("command", notebook_cli_commands())
def test_notebook_command_parses(command: str) -> None:
    argv = shlex.split(command)
    assert argv[0] == "ftkit"
    args = build_parser().parse_args(argv[1:])
    assert (ROOT / args.config).exists()
