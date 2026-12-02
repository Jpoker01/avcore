"""Run records of experiments - context, local result files and their MLflow upload."""

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import numbers
import os
import platform
import posixpath
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from matplotlib.figure import Figure

# 0 = different author, 1 = same author; score: higher = more likely the same author
PREDICTION_COLUMNS = ["id", "same", "score", "pred"]
PACKAGES = [
    "avcore",
    "scikit-learn",
    "xgboost",
    "optuna",
    "numpy",
    "pandas",
    "mlflow",
    "torch",
    "transformers",
]
DATABRICKS_VARIABLES = ["DATABRICKS_HOST", "DATABRICKS_TOKEN"]

# the limits of MLflow for a key and for a param value
MAX_KEY_LENGTH = 250
MAX_PARAM_LENGTH = 6000

_KEY_PATTERN = re.compile(r"[\w./\- ]+")
_FILE_NAME_PATTERN = re.compile(r"[\w.-]+")

CONTEXT_FILE = "context.json"
PACKAGES_FILE = "packages.json"
PARAMS_FILE = "params.json"
METRICS_FILE = "metrics.json"
MANIFEST_FILE = "manifest.json"
MANIFEST_TAG = "avcore.manifest_sha256"


@dataclass(frozen=True)
class RunContext:
    """Environment of a run.

    Attributes:
        environment: Commit, hashes, versions and hardware, logged as MLflow params.
        packages: Every installed distribution with its version, saved as a file.
    """

    environment: dict[str, str]
    packages: dict[str, str]


def _commit(project_dir: Path) -> str:
    """Return the HEAD commit of the git repo around project_dir, or "none" without one."""
    command = ["git", "-C", str(project_dir), "rev-parse", "HEAD"]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        # git is not installed, or project_dir is not inside a repo with a commit
        return "none"
    return result.stdout.strip()


def _lock_sha256(project_dir: Path) -> str:
    """Return the sha256 of uv.lock in project_dir, or "none" without the file."""
    lock_path = project_dir / "uv.lock"
    if not lock_path.is_file():
        return "none"
    # the same lock hashes the same on Windows (CRLF checkout) and Linux
    lock_bytes = lock_path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(lock_bytes).hexdigest()

def _sha256(path: Path) -> str:
    """Return the sha256 hex digest of a file, read in chunks."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _version(package: str) -> str:
    """Return the installed version of a package, or "not installed"."""
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _cgroup_value(name: str) -> str:
    """Return a cgroup v2 limit of this container (cpu.max, memory.max), or "none"."""
    path = Path("/sys/fs/cgroup") / name
    return path.read_text(encoding="utf-8").strip() if path.is_file() else "none"


def _gpu_params() -> dict[str, str]:
    """Return CUDA, cuDNN and GPU of torch, "none" without torch or without a GPU."""
    params = {
        "cuda_version": "none",
        "cudnn_version": "none",
        "gpu_count": "0",
        "gpu_name": "none",
        "gpu_vram_gb": "none",
    }
    # torch is an optional extra
    if importlib.util.find_spec("torch") is None:
        return params

    import torch

    # CPU builds of torch have no CUDA version
    params["cuda_version"] = str(torch.version.cuda or "none")
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        params["cudnn_version"] = str(torch.backends.cudnn.version())
        params["gpu_count"] = str(torch.cuda.device_count())
        params["gpu_name"] = properties.name
        params["gpu_vram_gb"] = str(round(properties.total_memory / 1024**3, 2))
    return params


def _check_key(kind: str, key: object) -> None:
    """Raise ValueError if a key is not a valid MLflow / Databricks key."""
    if not isinstance(key, str):
        raise ValueError(f"{kind} key {key!r} is not a string.")
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError(
            f"{kind} key {key[:20]!r}... is longer than {MAX_KEY_LENGTH} characters."
        )
    if not _KEY_PATTERN.fullmatch(key):
        raise ValueError(f"{kind} key {key!r} has a character MLflow does not allow.")
    # MLflow refuses "a/../b", "..", "." and "/a" as keys only at the upload
    is_plain = posixpath.normpath(key) == key and not key.startswith("/")
    if not is_plain or key in (".", "..") or key.startswith("../"):
        raise ValueError(f"{kind} key {key!r} is not a plain path.")


def collect_run_context(
    project_dir: Path,
    data_paths: Sequence[Path],
) -> RunContext:
    """Collect the commit, lock and data hashes, versions and hardware of a run.

    Call it once at the start of a run (it hashes every data file).

    Args:
        project_dir: Folder of the run; its git commit and the hash of its uv.lock are
            recorded when they exist, "none" otherwise.
        data_paths: Every data file the run reads.

    Returns:
        The run context.

    Raises:
        ValueError: If two data files share a file name, or a file name gives a key MLflow
            refuses.
    """
    names = [path.name for path in data_paths]
    if len(set(names)) != len(names):
        raise ValueError(f"Data file names are not unique: {names}")
    # the keys are uploaded only at the end of the run, so a bad name is refused now
    for name in names:
        _check_key("Param", f"data_sha256.{name}")

    environment = {
        "commit": _commit(project_dir),
        "uv_lock_sha256": _lock_sha256(project_dir),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": str(os.cpu_count()),
        "cgroup_cpu_max": _cgroup_value("cpu.max"),
        "cgroup_memory_max": _cgroup_value("memory.max"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        **{f"data_sha256.{path.name}": _sha256(path) for path in data_paths},
        **{f"version.{package}": _version(package) for package in PACKAGES},
        **_gpu_params(),
    }
    packages = {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
    }
    return RunContext(environment=environment, packages=dict(sorted(packages.items())))


def _check_file_name(name: str) -> None:
    """Raise ValueError if a table or figure name is not a plain file name."""
    if not _FILE_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"File name {name!r} is not allowed.")


def _is_plain_cell(value: object) -> bool:
    """Return True for a string, a number, a bool, a time or a missing value."""
    is_text = isinstance(value, str)
    # bool is a subclass of int, so True / False count as numbers too
    is_python_number = isinstance(value, (int, float))
    # not np.generic - np.bytes_ and np.void are ones too
    is_numpy_number = isinstance(value, (np.number, np.bool_))
    # an Optuna trials table holds start / end times and None for unfinished values
    is_time = isinstance(value, (pd.Timestamp, pd.Timedelta))
    is_missing = value is None or value is pd.NA or value is pd.NaT
    return is_text or is_python_number or is_numpy_number or is_time or is_missing


def _check_table(name: str, table_df: pd.DataFrame) -> None:
    """Raise ValueError for a bad file name or a cell that holds a list or an object."""
    _check_file_name(name)
    for column in table_df.columns:
        cells = [column, *table_df[column].astype(object)]
        if not all(_is_plain_cell(cell) for cell in cells):
            raise ValueError(
                f"Table {name} column {str(column)[:20]!r} holds a list or an object."
            )

def _check_params(context: RunContext, params: Mapping[str, object]) -> None:
    """Raise ValueError if a param repeats a context key, has a bad key or is too long."""
    overlap = sorted(set(context.environment) & set(params))
    if overlap:
        raise ValueError(f"Params repeat context keys: {overlap}")
    for key, value in {**context.environment, **params}.items():
        _check_key("Param", key)
        if len(str(value)) > MAX_PARAM_LENGTH:
            raise ValueError(
                f"Param {key} is longer than {MAX_PARAM_LENGTH} characters."
            )

def _check_metrics(metrics: Mapping[str, float]) -> None:
    """Raise ValueError if a metric has a bad key or is not a finite number."""
    for key, value in metrics.items():
        _check_key("Metric", key)
        # bool is a number in Python, but True is not a metric
        is_number = isinstance(value, numbers.Real) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value):
            raise ValueError(f"Metric {key} is not a finite number: {value!r}")


def write_run_files(
    run_dir: Path,
    *,
    context: RunContext,
    params: Mapping[str, object],
    metrics: Mapping[str, float],
    tables: Mapping[str, pd.DataFrame],
    figures: Mapping[str, Figure],
) -> None:
    """Write everything a run reports into a new folder - all checks first, then all files.

    The files go to run_dir.partial, which is renamed to run_dir once complete.

    Args:
        run_dir: Absolute folder that does not exist yet; its name is the run name.
        context: Output of collect_run_context.
        params: Hyperparameters and settings, at most MAX_PARAM_LENGTH characters each.
        metrics: Finite numbers.
        tables: Saved as <name>.csv; a cell holds a string, a number, a time or nothing.
        figures: Saved as <name>.png.

    Raises:
        FileExistsError: If run_dir or run_dir.partial already exists.
        ValueError: If any input fails a check (nothing is written then).
    """
    if not run_dir.is_absolute():
        raise ValueError(f"Run folder {run_dir} has to be absolute.")
    _check_file_name(run_dir.name)
    _check_params(context, params)
    _check_metrics(metrics)
    for name, table_df in tables.items():
        _check_table(name, table_df)
    for name in figures:
        _check_file_name(name)
    if run_dir.exists():
        raise FileExistsError(run_dir)

    partial_dir = run_dir.with_name(f"{run_dir.name}.partial")
    partial_dir.mkdir(parents=True, exist_ok=False)
    json_files = {
        CONTEXT_FILE: context.environment,
        PACKAGES_FILE: context.packages,
        PARAMS_FILE: {key: str(value) for key, value in params.items()},
        METRICS_FILE: {key: float(value) for key, value in metrics.items()},
    }
    for file_name, content in json_files.items():
        (partial_dir / file_name).write_text(
            json.dumps(content, indent=2), encoding="utf-8"
        )
    for name, table_df in tables.items():
        table_df.to_csv(partial_dir / f"{name}.csv", index=False)
    for name, figure in figures.items():
        figure.savefig(partial_dir / f"{name}.png", bbox_inches="tight")

    manifest = {
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": {path.name: _sha256(path) for path in sorted(partial_dir.iterdir())},
    }
    (partial_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    partial_dir.rename(run_dir)


def connect_tracking(tracking_uri: str, *, env_path: Path | None = None) -> None:
    """Point MLflow at the tracking server, optionally with credentials from a .env file.

    Args:
        tracking_uri: Any MLflow tracking URI, e.g. "databricks" or "sqlite:///mlflow.db";
            only "databricks" is checked for DATABRICKS_VARIABLES (token authentication),
            a profile URI such as "databricks://<profile>" is not.
        env_path: A .env file with the credentials, e.g. DATABRICKS_HOST and
            DATABRICKS_TOKEN; None uses only the variables already set.

    Raises:
        FileNotFoundError: If env_path is given and does not exist.
        RuntimeError: If tracking_uri is "databricks" and a credential is missing.
    """
    if env_path is not None:
        if not env_path.is_file():
            raise FileNotFoundError(env_path)
        # the .env file wins over a stale variable exported in the shell
        load_dotenv(env_path, override=True)
    if tracking_uri == "databricks":
        missing = [name for name in DATABRICKS_VARIABLES if not os.environ.get(name)]
        if missing:
            raise RuntimeError(f"Missing Databricks credentials: {missing}")
    mlflow.set_tracking_uri(tracking_uri)


def log_run_files(run_dir: Path, experiment_name: str) -> str:
    """Upload a folder written by write_run_files as one MLflow run named after the folder.

    Calling it again for the same folder is safe: a finished upload returns its existing
    run, a failed one is uploaded again as a new run (e.g. after a run without network).

    Args:
        run_dir: Folder written by write_run_files.
        experiment_name: Name of an MLflow experiment that exists already.

    Returns:
        The MLflow run id.

    Raises:
        RuntimeError: If the folder does not match its manifest or the experiment does not exist.
    """
    manifest_path = run_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    found = {
        path.name: _sha256(path)
        for path in run_dir.iterdir()
        if path.name != MANIFEST_FILE
    }
    if found != manifest["files"]:
        raise RuntimeError(f"The files in {run_dir} do not match its manifest.")
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError(f"Experiment {experiment_name} does not exist.")

    manifest_sha256 = _sha256(manifest_path)
    finished_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.`{MANIFEST_TAG}` = '{manifest_sha256}' and attributes.status = 'FINISHED'",
        output_format="list",
    )
    if finished_runs:
        return finished_runs[0].info.run_id

    context = json.loads((run_dir / CONTEXT_FILE).read_text(encoding="utf-8"))
    params = json.loads((run_dir / PARAMS_FILE).read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / METRICS_FILE).read_text(encoding="utf-8"))
    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=run_dir.name,
        tags={MANIFEST_TAG: manifest_sha256},
    ) as run:
        mlflow.log_params({**context, **params})
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir))
    return run.info.run_id
