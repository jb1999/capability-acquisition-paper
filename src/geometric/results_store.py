"""Storage for experiment results. Uses JSON for metadata and HDF5 for large arrays."""

import json
import h5py
import numpy as np
from pathlib import Path
from datetime import datetime
from pathlib import Path
RESULTS_DIR = Path("results")


def results_path(model_size: str, step: int, phase: str) -> Path:
    """Get result file path for a given checkpoint and phase."""
    dir_ = RESULTS_DIR / f"pythia-{model_size}-deduped"
    dir_.mkdir(parents=True, exist_ok=True)
    return dir_ / f"step{step:06d}_{phase}.json"


def hdf5_path(model_size: str, step: int, measure: str) -> Path:
    """Get HDF5 file path for large array results (eigenvalues, etc.)."""
    dir_ = RESULTS_DIR / f"pythia-{model_size}-deduped" / "hdf5"
    dir_.mkdir(parents=True, exist_ok=True)
    return dir_ / f"step{step:06d}_{measure}.h5"


def save_json_results(model_size: str, step: int, phase: str, data: dict):
    """Save JSON-serializable results."""
    path = results_path(model_size, step, phase)
    # Convert numpy types to Python types
    data = _convert_numpy(data)
    data["_meta"] = {
        "model_size": model_size,
        "step": step,
        "phase": phase,
        "saved_at": datetime.now().isoformat(),
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def load_json_results(model_size: str, step: int, phase: str) -> dict:
    """Load JSON results for a checkpoint."""
    path = results_path(model_size, step, phase)
    with open(path) as f:
        return json.load(f)


def save_hdf5_arrays(model_size: str, step: int, measure: str, arrays: dict[str, np.ndarray]):
    """Save large numpy arrays to HDF5."""
    path = hdf5_path(model_size, step, measure)
    with h5py.File(path, "w") as f:
        f.attrs["model_size"] = model_size
        f.attrs["step"] = step
        f.attrs["measure"] = measure
        f.attrs["saved_at"] = datetime.now().isoformat()
        for key, arr in arrays.items():
            f.create_dataset(key, data=arr, compression="gzip")
    return path


def load_hdf5_arrays(model_size: str, step: int, measure: str) -> dict[str, np.ndarray]:
    """Load arrays from HDF5."""
    path = hdf5_path(model_size, step, measure)
    arrays = {}
    with h5py.File(path, "r") as f:
        for key in f.keys():
            arrays[key] = f[key][:]
    return arrays


def result_exists(model_size: str, step: int, phase: str) -> bool:
    """Check if result already exists (for resuming interrupted runs)."""
    return results_path(model_size, step, phase).exists()


def _convert_numpy(obj):
    """Recursively convert numpy types to Python types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy(v) for v in obj]
    return obj
