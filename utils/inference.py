
"""Inference and checkpoint utilities for BiMamba-ESCN.

Includes batched forward inference and loading/exporting a frozen model bundle
(model weights + training-fold normalization statistics + patient threshold).
No statistics or threshold are fitted on prediction data.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import json
import pickle
import importlib.util
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import FoldNormalizer

FEATURE_KEYS = ("psd", "de", "plv", "wpli")
THRESHOLD_KEYS = ("threshold", "best_thr", "best_threshold", "youden_threshold", "tau")


def _get_model_class():
    """Support either a `models` package or the flat project layout."""
    try:
        from models import BiMambaESCN
        return BiMambaESCN
    except ImportError:
        # The supplied model file uses relative imports (from .gca/.gass),
        # although the recommended public layout keeps these files at project
        # root. Load them under a lightweight package name so relative imports
        # work without requiring users to create a models/ directory.
        package_name = "_bimamba_escn_runtime"
        model_name = package_name + ".bimamba_escn"
        if model_name in sys.modules:
            return sys.modules[model_name].BiMambaESCN
        module_dir = Path(__file__).resolve().parent
        # Support both layouts: project_root/inference.py and project_root/utils/inference.py.
        root = module_dir.parent if module_dir.name.lower() == "utils" else module_dir
        # A package __init__.py is not required for this runtime namespace.
        import types
        package = types.ModuleType(package_name)
        package.__path__ = [str(root)]
        sys.modules[package_name] = package
        spec = importlib.util.spec_from_file_location(
            model_name, root / "bimamba_escn.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot locate {root / 'bimamba_escn.py'}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[model_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(model_name, None)
            raise
        return module.BiMambaESCN


@torch.no_grad()
def predict_logits_batched(model, psd, de, plv, wpli, batch_size=64, device=None):
    """Return logits in input order; input arrays/tensors must already be normalized."""
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    tensors = [x if torch.is_tensor(x) else torch.as_tensor(x)
               for x in (psd, de, plv, wpli)]
    n = len(tensors[0])
    if n == 0 or any(x.ndim != 4 or len(x) != n for x in tensors):
        raise ValueError("Each feature must be a nonempty [N,T,C,F] tensor with matching N.")
    if any(x.shape != tensors[0].shape for x in tensors):
        raise ValueError("All four feature tensors must have identical [N,T,C,F] shapes.")
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)
    loader = DataLoader(TensorDataset(*tensors), batch_size=int(batch_size),
                        shuffle=False, drop_last=False, num_workers=0)
    outputs = []
    model.eval()
    for batch in loader:
        batch = [x.to(device=device, dtype=torch.float32) for x in batch]
        logits = model(*batch)
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Expected model output [batch,2], got {tuple(logits.shape)}.")
        if not torch.isfinite(logits).all():
            raise ValueError("Model produced NaN or Inf logits.")
        outputs.append(logits.detach().cpu())
    return torch.cat(outputs, dim=0)


def _array(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _first(mapping, names):
    if not isinstance(mapping, Mapping):
        return None
    for key in names:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _load_torch_file(path):
    """Load tensor-only bundles; support PyTorch versions before weights_only."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # weights_only was added after PyTorch 1.13
        # Only load checkpoints from a trusted source. The published bundle is
        # composed of tensors and primitive metadata, not arbitrary user objects.
        return torch.load(path, map_location="cpu")
    except (pickle.UnpicklingError, RuntimeError, KeyError, AttributeError, IndexError) as exc:
        raise ValueError(
            "Cannot load this checkpoint as a supported state_dict/inference bundle. "
            "Use a compatible checkpoint exported by this project. "
            f"Detail: {str(exc)[-220:]}"
        ) from exc


def _json_metadata(metadata):
    if "inference_metadata_json" not in metadata:
        return dict(metadata)
    result = dict(metadata)
    raw = result.pop("inference_metadata_json")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, torch.Tensor):
        raw = raw.item()
    if isinstance(raw, np.ndarray):
        raw = raw.item()
    if isinstance(raw, str):
        decoded = json.loads(raw)
        if not isinstance(decoded, Mapping):
            raise ValueError("inference_metadata_json must encode a JSON object.")
        result.update(decoded)
    return result


def _compare_config_metadata(metadata, cfg):
    for section in ("model", "sequence", "features"):
        expected_section = cfg.get(section, {})
        candidates = [metadata.get(section + "_cfg"), metadata.get(section + "_config")]
        for container in ("cfg", "config"):
            if isinstance(metadata.get(container), Mapping):
                candidates.append(metadata[container].get(section))
        if section == "features":
            candidates.append(metadata)
        for observed in candidates:
            if not isinstance(observed, Mapping):
                continue
            for key, expected in expected_section.items():
                if key not in observed:
                    continue
                if section == "model" and key == "dropout":
                    continue  # Dropout has no effect in eval mode.
                if not np.array_equal(_array(observed[key]), np.asarray(expected)):
                    raise ValueError(f"Checkpoint metadata disagrees with config: {section}.{key}.")
    class_map = metadata.get("class_to_idx")
    if class_map is not None and class_map != {"UWS": 0, "MCS": 1}:
        raise ValueError("Checkpoint class order must be UWS=0, MCS=1.")


def load_weights(path, cfg, model_class=None):
    """Load a BiMamba-ESCN state_dict with strict parameter matching."""
    if not path or not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path!r}")
    saved = _load_torch_file(path)
    if not isinstance(saved, Mapping):
        raise ValueError("Expected a state_dict or checkpoint dictionary.")
    state = _first(saved, ("model_state_dict", "state_dict", "model_state", "model", "net", "weights"))
    metadata = dict(saved) if state is not None else {}
    if state is None:
        state = saved
    if not isinstance(state, Mapping) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("No supported model state_dict found in checkpoint.")
    state = dict(state)
    for prefix in ("module.", "_orig_mod.", "model."):
        if all(str(key).startswith(prefix) for key in state):
            state = {str(key)[len(prefix):]: value for key, value in state.items()}
    metadata = _json_metadata(metadata)
    _compare_config_metadata(metadata, cfg)
    if not all(bool(torch.isfinite(t).all()) for t in state.values()):
        raise ValueError("Checkpoint contains non-finite model parameters.")
    model_class = model_class or _get_model_class()
    model = model_class(**cfg["model"])
    model.load_state_dict(state, strict=True)
    model.eval()
    model.training_sources = set(metadata.get("training_sources", []))
    print(f"[MODEL] Loaded {len(state)} tensors with strict=True.")
    return model, metadata


def _find_stat(source, feature, kind):
    family = "de_bands" if feature == "de" else feature
    nested = _first(source, (kind + "_", kind, kind + "s"))
    if isinstance(nested, Mapping):
        value = _first(nested, (feature, family))
        if value is not None:
            return value
    return _first(source, (f"{feature}_{kind}", f"{kind}_{feature}",
                           f"{family}_{kind}", f"{kind}_{family}"))


def _normalizer(source, cfg):
    nested = _first(source, ("normalizer", "fold_normalizer", "normalization",
                             "norm_stats", "normalizer_state"))
    if isinstance(nested, Mapping):
        source = nested
    shape = (int(cfg["model"]["chans"]), int(cfg["model"]["bands"]))
    stats = {"mean": {}, "std": {}}
    missing = []
    for kind in ("mean", "std"):
        for feature in FEATURE_KEYS:
            item = _find_stat(source, feature, kind)
            if item is None:
                missing.append(f"{feature}_{kind}")
                continue
            arr = np.asarray(_array(item), dtype=np.float32)
            if arr.shape == shape:
                arr = arr[None, :, :]
            if arr.shape != (1, *shape) or not np.isfinite(arr).all():
                raise ValueError(f"{feature}_{kind} must be finite [1,C,F] or [C,F].")
            if kind == "std" and np.any(arr <= 0):
                raise ValueError(f"{feature}_std must be strictly positive.")
            stats[kind][feature] = arr
    if len(missing) == 8:
        return None
    if missing:
        raise ValueError("Incomplete training normalization statistics: " + ", ".join(missing))
    return FoldNormalizer(mean_=stats["mean"], std_=stats["std"])


def _threshold(value):
    if value is None:
        return None
    raw = _array(value)
    if raw.size != 1:
        raise ValueError("The patient-level threshold must be a single scalar.")
    threshold = float(raw.item())
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The patient-level threshold must be finite and in [0,1].")
    return threshold


def load_assets(checkpoint_path, cfg, stats_file=None, threshold=None, model_class=None):
    """Restore model, training-fold normalizer and (if available) patient threshold."""
    model, saved = load_weights(checkpoint_path, cfg, model_class=model_class)
    external = {}
    if stats_file:
        with np.load(stats_file, allow_pickle=False) as data:
            external = {key: data[key] for key in data.files}
    normalizer = _normalizer(saved, cfg)
    if stats_file:
        external_normalizer = _normalizer(external, cfg)
        if external_normalizer is None:
            raise ValueError("The supplied NPZ contains no complete training normalization statistics.")
        if normalizer is not None:
            for feature in FEATURE_KEYS:
                for field in ("mean_", "std_"):
                    if not np.allclose(getattr(normalizer, field)[feature],
                                       getattr(external_normalizer, field)[feature],
                                       atol=0, rtol=1e-6):
                        raise ValueError(f"Conflicting {field} for {feature} in checkpoint and stats NPZ.")
        normalizer = external_normalizer
    candidates = [threshold, _first(saved, THRESHOLD_KEYS), _first(external, THRESHOLD_KEYS)]
    values = [_threshold(value) for value in candidates if value is not None]
    if values and not np.allclose(values, values[0], atol=1e-7, rtol=0):
        raise ValueError("Conflicting patient-level thresholds in supplied assets.")
    tau = values[0] if values else None
    if normalizer is None:
        raise ValueError(
            "Checkpoint is missing the original training-fold normalization statistics. "
            "Supply stats_file; do not fit normalization on prediction patients."
        )
    print("[NORM] Restored training-fold means and standard deviations.")
    print("[VOTE] " + (f"Patient voting threshold={tau:.10g}" if tau is not None
                       else "No threshold supplied; patient class must remain undefined."))
    return model, normalizer, tau


def export_for_prediction(path, model, normalizer, best_thr=None, *, cfg=None, records=()):
    """Save a portable tensor-only bundle for one trained fold/model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {path}")
    stats = {field: {key: torch.as_tensor(getattr(normalizer, field)[key]).detach().cpu()
                     for key in FEATURE_KEYS} for field in ("mean_", "std_")}
    bundle = {
        "model_state_dict": {key: value.detach().cpu()
                             for key, value in model.state_dict().items()},
        "normalizer": {"mean": stats["mean_"], "std": stats["std_"]},
        "class_to_idx": {"UWS": 0, "MCS": 1},
    }
    if best_thr is not None:
        bundle["best_thr"] = torch.tensor(_threshold(best_thr), dtype=torch.float64)
    if cfg is not None:
        metadata = {section + "_cfg": cfg[section]
                    for section in ("model", "sequence", "features")}
        metadata["class_to_idx"] = {"UWS": 0, "MCS": 1}
        metadata["training_sources"] = sorted({record.source for record in records if record.source})
        bundle["inference_metadata_json"] = json.dumps(metadata)
    torch.save(bundle, path)
    return path

