import hashlib
import os
import subprocess
from pathlib import Path
from unittest import mock

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import pytest

from avcore import tracking


def _git(repo_dir, *args):
    """Run a git command in a test repo, with a committer name and email."""
    subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            *args,
        ],
        check=True,
        capture_output=True,
    )


@pytest.fixture(autouse=True)
def isolated_environment():
    """Restore os.environ and the tracking URI that the tested functions change."""
    tracking_uri = mlflow.get_tracking_uri()
    with mock.patch.dict(os.environ):
        yield
    mlflow.set_tracking_uri(tracking_uri)


@pytest.fixture
def project_dir(tmp_path):
    """Project folder of a git repo with one commit."""
    repo_dir = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    project = repo_dir / "project"
    project.mkdir()
    (project / "uv.lock").write_bytes(b"lock\r\n")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-q", "-m", "init")
    return project


@pytest.fixture
def context():
    """A small run context, as collect_run_context returns it."""
    return tracking.RunContext(
        environment={"commit": "abc"}, packages={"pandas": "2.3.3"}
    )


@pytest.fixture
def experiment(tmp_path):
    """An experiment in a local sqlite store, with its artifacts in tmp_path."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment(
        "test", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    return "test"


def _predictions_df():
    """A valid predictions table with two pairs."""
    return pd.DataFrame(
        {"id": ["a", "b"], "same": [1, 0], "score": [0.9, 0.2], "pred": [1, 0]}
    )


def _write(run_dir, context, **changes):
    """Write a valid run folder, with some arguments replaced."""
    arguments = {
        "params": {"lr": 1e-5},
        "metrics": {"test_f1": 0.9},
        "tables": {"predictions-test": _predictions_df()},
        "figures": {},
    }
    tracking.write_run_files(run_dir, context=context, **{**arguments, **changes})


def test_collect_run_context_records_commit_lock_and_data_hashes(project_dir, tmp_path):
    """The context holds HEAD, the LF sha256 of uv.lock and the sha256 of each data file."""
    data_path = tmp_path / "train.jsonl"
    data_path.write_bytes(b'{"id": "a"}\n')
    run_context = tracking.collect_run_context(
        project_dir, [data_path]
    )
    head = subprocess.run(
        ["git", "-C", str(project_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert run_context.environment["commit"] == head
    assert (
        run_context.environment["uv_lock_sha256"]
        == hashlib.sha256(b"lock\n").hexdigest()
    )
    assert (
        run_context.environment["data_sha256.train.jsonl"]
        == hashlib.sha256(b'{"id": "a"}\n').hexdigest()
    )
    expected_keys = {
        "started_at",
        "python_version",
        "cgroup_cpu_max",
        "version.mlflow",
        "version.avcore",
        "gpu_name",
    }
    assert expected_keys <= run_context.environment.keys()
    assert "pandas" in run_context.packages


@pytest.mark.parametrize("change", ["modified", "untracked"])
def test_collect_run_context_accepts_an_unclean_repo(project_dir, change):
    """A modified or an untracked file does not stop the run; the context holds HEAD."""
    if change == "modified":
        (project_dir / "uv.lock").write_text("changed\n")
    else:
        (project_dir / "new_module.py").write_text("x = 1\n")
    data_paths = []
    run_context = tracking.collect_run_context(project_dir, data_paths)
    assert len(run_context.environment["commit"]) == 40


@pytest.mark.parametrize("missing", ["repo", "git"])
def test_collect_run_context_records_none_without_git_and_lock(
    tmp_path, monkeypatch, missing
):
    """A folder outside a git repo, or a machine without git, and no uv.lock record "none"."""
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    if missing == "git":
        run = mock.Mock(side_effect=FileNotFoundError("git"))
        monkeypatch.setattr(tracking.subprocess, "run", run)
    data_paths = []
    run_context = tracking.collect_run_context(project_dir, data_paths)
    assert run_context.environment["commit"] == "none"
    assert run_context.environment["uv_lock_sha256"] == "none"


@pytest.mark.parametrize(
    ("run_name", "changes"),
    [
        ("run", {"metrics": {"test_f1": float("nan")}}),
        ("run", {"metrics": {"test_f1": True}}),
        ("run", {"params": {"commit": "replaced"}}),
        ("run", {"params": {"note": "x" * 6001}}),
        ("run", {"params": {"f1@0.5": 1}}),
        ("run", {"params": {"a/../b": 1}}),
        ("run", {"metrics": {"/test_f1": 0.9}}),
        (
            "run",
            {"tables": {"trials": pd.DataFrame({"pair": [["text one", "text two"]]})}},
        ),
        ("run", {"tables": {"sub/trials": pd.DataFrame({"a": [1]})}}),
        ("run x", {}),
        ("run", {"figures": {"sub/confusion_matrix": None}}),
        (
            "run",
            {"tables": {"trials": pd.DataFrame({"note": [np.bytes_(b"x" * 101)]})}},
        ),
    ],
)
def test_write_run_files_rejects_invalid_input_and_writes_nothing(
    tmp_path, context, run_name, changes
):
    """Every invalid input raises ValueError before any file or folder is written."""
    with pytest.raises(ValueError):
        _write(tmp_path / run_name, context, **changes)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"params": {"note": "x" * 6000}},
        {"tables": {"trials": pd.DataFrame({"note": ["x" * 101]})}},
        {"tables": {"prediction_errors": pd.DataFrame({"error": [0.5]})}},
    ],
)
def test_write_run_files_accepts_long_values_and_any_table_name(