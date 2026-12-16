"""`deploy/lsf/launch_multinode.sh` passes parts of the job's environment on to the nodes.

`blaunch` starts a fresh shell on every node, so a variable reaches the training processes only if
the launcher writes it into the command it hands to `blaunch`. These tests run the launcher with a
stand-in `blaunch` that prints that command.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

LAUNCHER = pathlib.Path(__file__).resolve().parents[2] / "deploy" / "lsf" / "launch_multinode.sh"
OPTIONAL = {
    "TORCHINDUCTOR_LAYOUT_OPTIMIZATION": "0",
    "TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS": "60",
}


def _node_command(tmp_path: pathlib.Path, **variables: str) -> str:
    """The command the launcher hands to `blaunch` for a two-node job with `variables` set."""
    stand_in = tmp_path / "blaunch"
    stand_in.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "${@: -1}"\n')
    stand_in.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "LSB_MCPU_HOSTS": "hostA 96 hostB 96",
        "LSB_JOBID": "1234",
        "MIA_TRAIN": "/repo",
        "VENV": "/venv",
        "PYTHONPATH": "/pinned/src",
        **variables,
    }
    done = subprocess.run(
        ["bash", str(LAUNCHER), "8", "/run.toml"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout[done.stdout.index("cd '/repo'") :]


@pytest.mark.unit
def test_optional_variables_reach_the_nodes_when_the_job_sets_them(tmp_path: pathlib.Path) -> None:
    command = _node_command(tmp_path, **OPTIONAL)
    assert "export PYTHONPATH='/pinned/src'" in command
    for name, value in OPTIONAL.items():
        assert f"export {name}='{value}'" in command
    assert command.rstrip().endswith("'src/train.py' --config '/run.toml'")


@pytest.mark.unit
def test_unset_variables_are_not_exported(tmp_path: pathlib.Path) -> None:
    command = _node_command(tmp_path)
    assert "export PYTHONPATH='/pinned/src'" in command
    for name in OPTIONAL:
        assert name not in command
