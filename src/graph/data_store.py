
from threading import RLock
from typing import Any


_DATASETS: dict[str, Any] = {}
_LOCK = RLock()


def register_dataset(dataset_id: str, df: Any) -> None:
    """Register a DataFrame for use by a workflow."""

    if not dataset_id:
        raise ValueError("dataset_id cannot be empty.")

    if df is None or not hasattr(df, "columns"):
        raise TypeError("A valid Pandas DataFrame is required.")

    with _LOCK:
        _DATASETS[dataset_id] = df


def get_dataset(dataset_id: str) -> Any:
    """Retrieve a DataFrame using its workflow dataset ID."""

    with _LOCK:
        if dataset_id not in _DATASETS:
            raise KeyError(
                f"Dataset '{dataset_id}' was not found. "
                "It may have been lost after restarting the process."
            )

        return _DATASETS[dataset_id]


def update_dataset(dataset_id: str, df: Any) -> None:
    """Replace the stored DataFrame after approved cleaning."""

    if df is None or not hasattr(df, "columns"):
        raise TypeError("A valid DataFrame is required.")

    with _LOCK:
        if dataset_id not in _DATASETS:
            raise KeyError(
                f"Dataset '{dataset_id}' is not registered."
            )

        _DATASETS[dataset_id] = df


def remove_dataset(dataset_id: str) -> None:
    """Remove a dataset from memory when no longer needed."""

    with _LOCK:
        _DATASETS.pop(dataset_id, None)
