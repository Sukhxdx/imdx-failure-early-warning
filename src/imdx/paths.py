"""Repository-relative paths. No machine-specific paths."""

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root (parent of src/)."""
    return Path(__file__).resolve().parents[2]


def default_train_csv() -> Path:
    return repo_root() / "data" / "raw" / "train.csv"


def default_eda_dir() -> Path:
    return repo_root() / "reports" / "eda"
