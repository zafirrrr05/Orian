"""
bin_loader.py — Loads HuggingFace pytorch_model.bin weights.

HuggingFace .bin files are PyTorch state_dict pickles. We load them using
Python's pickle module (the format is safe for first-party HF files) and
extract the underlying numpy arrays without requiring PyTorch.

If PyTorch is available, we use it for clean tensor extraction.
If not, we fall back to a pure-numpy pickle extraction approach.
"""

import pickle
import struct
import numpy as np


def load_bin(path: str) -> dict[str, np.ndarray]:
    """
    Load a HuggingFace pytorch_model.bin file and return {name: np.ndarray}.

    Tries PyTorch first (cleaner), falls back to raw pickle parsing.
    All tensors are returned as float32.

    Args:
        path: Path to the .bin file

    Returns:
        dict mapping normalized tensor name → np.ndarray (float32)
    """
    try:
        return _load_bin_via_torch(path)
    except ImportError:
        return _load_bin_via_pickle(path)


def _load_bin_via_torch(path: str) -> dict[str, np.ndarray]:
    """Load using PyTorch if available (cleanest approach)."""
    import torch  # type: ignore
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    weights = {}
    for name, tensor in state_dict.items():
        arr = tensor.numpy().astype(np.float32)
        weights[_normalize_key(name)] = arr
    return weights


def _load_bin_via_pickle(path: str) -> dict[str, np.ndarray]:
    """
    Fallback: parse the pickle file and extract numpy arrays.

    PyTorch .bin files use a zip archive containing 'archive/data.pkl'
    plus individual tensor storage files. We use zipfile + pickle.
    """
    import zipfile
    import io

    with zipfile.ZipFile(path, "r") as zf:
        # Read the main pickle
        with zf.open("archive/data.pkl") as pkl_file:
            data = pkl_file.read()

        # Build a custom Unpickler that resolves torch storage references
        storage_files = {name: name for name in zf.namelist() if "data/" in name}

        class TorchUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Return a placeholder for torch storage types
                return _StoragePlaceholder

            def persistent_load(self, pid):
                # pid is (storage_type, key, location, dtype_str, count)
                if isinstance(pid, tuple) and len(pid) >= 5:
                    storage_key = pid[1]
                    dtype_str = str(pid[3]) if len(pid) > 3 else "float32"
                    count = pid[4] if len(pid) > 4 else 0
                    data_path = f"archive/data/{storage_key}"
                    if data_path in zf.namelist():
                        raw = zf.read(data_path)
                        dtype = _torch_dtype_to_numpy(dtype_str)
                        arr = np.frombuffer(raw, dtype=dtype)
                        return arr
                return None

        unpickler = TorchUnpickler(io.BytesIO(data))
        try:
            state_dict = unpickler.load()
        except Exception:
            raise RuntimeError(
                "Could not parse .bin file without PyTorch. "
                "Please install PyTorch (cpu-only): pip install torch --index-url "
                "https://download.pytorch.org/whl/cpu"
            )

    weights = {}
    for name, tensor in state_dict.items():
        if isinstance(tensor, np.ndarray):
            weights[_normalize_key(name)] = tensor.astype(np.float32)
    return weights


class _StoragePlaceholder:
    """Placeholder for torch storage types during pickle parsing."""
    pass


def _torch_dtype_to_numpy(dtype_str: str) -> np.dtype:
    """Map PyTorch dtype string to numpy dtype."""
    mapping = {
        "torch.float32": np.float32,
        "torch.float16": np.float16,
        "torch.int64": np.int64,
        "torch.int32": np.int32,
        "float": np.float32,
        "half": np.float16,
        "long": np.int64,
    }
    return np.dtype(mapping.get(dtype_str, np.float32))


def _normalize_key(name: str) -> str:
    """
    Normalize PyTorch state_dict key names to internal format.

    GPT-2 keys:
      'transformer.wte.weight' → 'wte.weight'
      'transformer.h.0.attn.c_attn.weight' → 'h.0.attn.c_attn.weight'
      'lm_head.weight' → 'lm_head.weight'

    LLaMA keys:
      'model.embed_tokens.weight' → 'embed_tokens.weight'
      'model.layers.0.self_attn.q_proj.weight' → 'layers.0.self_attn.q_proj.weight'
    """
    if name.startswith("transformer."):
        return name[len("transformer."):]
    if name.startswith("model."):
        return name[len("model."):]
    return name
