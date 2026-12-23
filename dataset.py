"""Dataset utilities for BiMamba-ESCN.

This module combines feature loading, patient/record validation, fold-specific
normalization, and sequence construction. It does not fit normalization on
held-out patients: callers must fit FoldNormalizer using training records only.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

DEFAULT_CHANS = 10
DEFAULT_BANDS = 5
NODE_ATOL = 1e-6
_CLASS = {"UWS": 0, "MCS": 1}

# Optional CSV mapping for datasets in which one patient has multiple records.
# CSV columns: record_id,subject_id. Leave None only when the cohort truly has
# one NPZ file per patient (as in the supplied reference configuration).
PATIENT_MAP_CSV = None
MISSING_SUBJECT_ID = "one_file_per_patient"
ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "default.yaml"


def _scalar_text(d, key):
    if key not in d:
        return ""
    a = np.asarray(d[key])
    if a.size != 1:
        raise ValueError(f"Metadata field {key!r} must contain one value, got {a.shape}.")
    item = a.item()
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    return str(item).strip()


@lru_cache(maxsize=4)
def _read_patient_map(path, _mtime_ns):
    result = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not {"record_id", "subject_id"}.issubset(rows.fieldnames or []):
            raise ValueError("Patient map must have columns record_id,subject_id.")
        for row in rows:
            record, patient = [(row.get(k) or "").strip() for k in ("record_id", "subject_id")]
            if not record or not patient or record in result:
                raise ValueError(f"{path}:{rows.line_num}: empty ID or duplicate record_id.")
            result[record] = patient
    return result


def _identity(fp, d):
    path = Path(fp)
    group = path.parent.name.upper()
    tag = re.fullmatch(r"(MCS|UWS)_([^_]+)(?:_.+)?", path.stem, re.I)
    short = re.fullmatch(r"([0-9]+)_([01])", path.stem)
    labels = []
    if group in _CLASS:
        labels.append(_CLASS[group])
    if tag:
        labels.append(_CLASS[tag[1].upper()])
    if short:
        labels.append(int(short[2]))
    name = _scalar_text(d, "class_name").upper()
    value = _scalar_text(d, "label")
    if name:
        if name not in _CLASS:
            raise ValueError(f"{path.name}: unknown class_name {name!r}.")
        labels.append(_CLASS[name])
    if value:
        if value not in ("0", "1"):
            raise ValueError(f"{path.name}: label must be 0 (UWS) or 1 (MCS).")
        labels.append(int(value))
    if not labels or len(set(labels)) != 1:
        raise ValueError(f"{path.name}: missing or conflicting class labels: {labels}.")
    lab = labels[0]

    record = _scalar_text(d, "record_id")
    if not record:
        record = (("MCS" if lab else "UWS") + "_" + short[1]) if short else path.stem

    subject = _scalar_text(d, "subject_id")
    flag = _scalar_text(d, "patient_mapping_confirmed").lower()
    if flag not in ("", "true", "1", "false", "0"):
        raise ValueError(f"{path.name}: invalid patient_mapping_confirmed value {flag!r}.")
    if flag in ("false", "0"):
        subject = ""

    if PATIENT_MAP_CSV:
        map_path = Path(PATIENT_MAP_CSV).expanduser().resolve()
        mapping = _read_patient_map(str(map_path), map_path.stat().st_mtime_ns)
        if record not in mapping:
            raise ValueError(f"{path.name}: record_id {record!r} is missing from the patient map.")
        if subject and mapping[record] != subject:
            raise ValueError(f"{path.name}: confirmed subject_id conflicts with the patient map.")
        subject = mapping[record]

    if not subject:
        if MISSING_SUBJECT_ID == "one_file_per_patient":
            subject = record
        elif MISSING_SUBJECT_ID == "legacy_filename" and tag:
            subject = tag[1].upper() + "_" + tag[2]
        else:
            raise ValueError(
                f"{path.name} (record_id={record}): no verified patient ID. "
                "Provide subject_id in the NPZ or configure a patient mapping CSV."
            )
    return lab, subject, record


def parse_label_pid_fid(fp: str) -> Tuple[int, str, str]:
    with np.load(fp, allow_pickle=False) as d:
        return _identity(fp, d)


def list_npz_files(folder: str) -> List[str]:
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder not found: {folder}")
    return sorted(str(p) for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() == ".npz")


def collect_files(mcs_dir: str, uws_dir: str):
    files, labels, patients, records = [], [], [], []
    seen_records, patient_labels = set(), {}
    for folder, expected in ((mcs_dir, 1), (uws_dir, 0)):
        for fp in list_npz_files(folder):
            lab, patient, record = parse_label_pid_fid(fp)
            if lab != expected:
                raise ValueError(f"{fp}: label disagrees with the configured class directory.")
            if record in seen_records:
                raise ValueError(f"Duplicate record_id {record!r}.")
            if patient in patient_labels and patient_labels[patient] != lab:
                raise ValueError(f"Patient {patient!r} has conflicting diagnoses.")
            seen_records.add(record)
            patient_labels[patient] = lab
            files.append(fp)
            labels.append(lab)
            patients.append(patient)
            records.append(record)
    return (np.asarray(files, dtype=object), np.asarray(labels, dtype=np.int64),
            np.asarray(patients, dtype=object), np.asarray(records, dtype=object))


def pool_pair_to_nodal_strength(x: np.ndarray, chans: int = DEFAULT_CHANS,
                                bands: int = DEFAULT_BANDS) -> np.ndarray:
    """Average each channel's connectivity to the other C-1 channels."""
    a = np.asarray(x)
    if chans < 2:
        raise ValueError("At least two channels are required for connectivity.")
    if a.ndim == 3 and a.shape[1:] == (chans * chans, bands):
        a = a.reshape(a.shape[0], chans, chans, bands)
    if a.ndim != 4 or a.shape[1:] != (chans, chans, bands):
        raise ValueError(f"Expected [E,{chans},{chans},{bands}] or [E,{chans*chans},{bands}], got {a.shape}.")
    off = np.where(np.eye(chans, dtype=bool)[None, :, :, None], 0.0, a)
    if not np.isfinite(off).all():
        raise ValueError("Non-finite off-diagonal connectivity.")
    if not np.allclose(off, off.swapaxes(1, 2), atol=NODE_ATOL, rtol=0):
        raise ValueError("Pair array must be a full symmetric matrix, not one triangle or a pair list.")
    return (off.sum(axis=2, dtype=np.float64) / (chans - 1)).astype(np.float32)


def _read_connectivity(d, name, chans, bands):
    matrix_key = name + "_matrix"
    if name not in d:
        if matrix_key not in d:
            raise KeyError(f"Neither {name!r} nor {matrix_key!r} is present.")
        return pool_pair_to_nodal_strength(d[matrix_key], chans, bands)
    a = d[name]
    if a.ndim == 3 and a.shape[1:] == (chans, bands):
        nodes = a.astype(np.float32, copy=False)
    else:
        nodes = pool_pair_to_nodal_strength(a, chans, bands)
    if matrix_key in d:
        check = pool_pair_to_nodal_strength(d[matrix_key], chans, bands)
        if nodes.shape != check.shape or not np.allclose(nodes, check, atol=NODE_ATOL, rtol=0):
            raise ValueError(f"{name}: saved features disagree with {matrix_key}.")
    return nodes


def _features(d, fp, chans, bands):
    feats = (np.asarray(d["psd"], dtype=np.float32),
             np.asarray(d["de_bands"], dtype=np.float32),
             _read_connectivity(d, "plv", chans, bands),
             _read_connectivity(d, "wpli", chans, bands))
    for key, arr in zip(("psd", "de_bands", "plv", "wpli"), feats):
        if arr.ndim != 3 or arr.shape[1:] != (chans, bands) or arr.shape[0] == 0:
            raise ValueError(f"{fp}: {key} shape {arr.shape}; expected nonempty [E,{chans},{bands}].")
        if arr.shape[0] != feats[0].shape[0] or not np.isfinite(arr).all():
            raise ValueError(f"{fp}: {key} has mismatched epoch count or non-finite values.")
    return feats


def read_feature_arrays(fp, chans=DEFAULT_CHANS, bands=DEFAULT_BANDS):
    """Read the four feature arrays from one NPZ without assigning a patient ID."""
    with np.load(fp, allow_pickle=False) as d:
        return _features(d, fp, chans, bands)


def _runs(d, n):
    """Return slices of consecutive original epochs; legacy files assume continuity."""
    if "epoch_indices" not in d:
        if "dropped_epoch_indices" in d and d["dropped_epoch_indices"].size:
            raise ValueError("Dropped epochs are recorded, but epoch_indices is missing.")
        return [(0, n)] if n else []
    ids = np.asarray(d["epoch_indices"])
    if ids.shape != (n,) or ids.dtype.kind not in "iu":
        raise ValueError("epoch_indices must be a 1D integer array with one index per epoch.")
    if n and (ids[0] < 0 or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("epoch_indices must be nonnegative and strictly increasing.")
    edges = [0, *(np.flatnonzero(np.diff(ids) != 1) + 1).tolist(), n]
    return list(zip(edges, edges[1:])) if n else []


@dataclass(frozen=True)
class _RunKey:
    record: str
    start: int


def load_frames_raw(fp: str, chans: int = DEFAULT_CHANS, bands: int = DEFAULT_BANDS):
    with np.load(fp, allow_pickle=False) as d:
        lab, patient, record = _identity(fp, d)
        feats = _features(d, fp, chans, bands)
        n = len(feats[0])
        runs = _runs(d, n)
    fid = np.full(n, record, dtype=object)
    if len(runs) > 1:
        for first, last in runs:
            fid[first:last].fill(_RunKey(record, first))
    return (*feats, np.full(n, lab, dtype=np.int64),
            np.full(n, patient, dtype=object), fid)


def expand_files(file_subset: np.ndarray, chans: int = DEFAULT_CHANS, bands: int = DEFAULT_BANDS):
    columns = [[] for _ in range(7)]
    for fp in file_subset:
        for col, arr in zip(columns, load_frames_raw(fp, chans, bands)):
            col.append(arr)
    if not columns[0]:
        raise ValueError("The file subset is empty.")
    return [np.concatenate(col, axis=0) for col in columns]


@dataclass
class FoldNormalizer:
    mean_: Dict[str, np.ndarray]
    std_: Dict[str, np.ndarray]

    @staticmethod
    def fit(psd, de, plv, wpli) -> "FoldNormalizer":
        mean_, std_ = {}, {}
        for name, arr in (("psd", psd), ("de", de), ("plv", plv), ("wpli", wpli)):
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[0] == 0 or not np.isfinite(arr).all():
                raise ValueError(f"Cannot fit normalization on invalid {name} array {arr.shape}.")
            mean_[name] = arr.mean(axis=0, keepdims=True).astype(np.float32)
            std_[name] = (arr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
        return FoldNormalizer(mean_=mean_, std_=std_)

    def transform_one(self, arr: np.ndarray, name: str) -> np.ndarray:
        if name not in self.mean_ or name not in self.std_:
            raise KeyError(f"Missing normalization statistics for {name}.")
        return ((np.asarray(arr, dtype=np.float32) - self.mean_[name]) / self.std_[name]).astype(np.float32)

    def transform(self, psd, de, plv, wpli):
        return tuple(self.transform_one(arr, name) for name, arr in
                     (("psd", psd), ("de", de), ("plv", plv), ("wpli", wpli)))


def _window_ranges(n, seq_len, stride, pad_last):
    if not all(isinstance(x, (int, np.integer)) and x >= 1 for x in (seq_len, stride)):
        raise ValueError("seq_len and stride must be positive integers.")
    for start in range(0, n, stride):
        stop = start + seq_len
        if stop <= n:
            yield start, stop
        elif pad_last:
            yield start, n
        else:
            break


def pack_sequences_by_file(psd, de, plv, wpli, y, pid, fid,
                           seq_len=5, stride=None, pad_last=False):
    """Build non-overlapping (by default) windows within each continuous record."""
    stride = seq_len if stride is None else stride
    features = [np.asarray(a) for a in (psd, de, plv, wpli)]
    y = np.asarray(y)
    pid = np.asarray(pid, dtype=object)
    fid = np.asarray(fid, dtype=object)
    if (y.ndim != 1 or pid.shape != y.shape or fid.shape != y.shape or
            any(a.ndim != 3 or a.shape != features[0].shape or len(a) != len(y) for a in features)):
        raise ValueError("Epoch features [E,C,F], labels, patient IDs and record IDs must align.")
    groups, owners = {}, {}
    for i, key in enumerate(fid):
        record = key.record if isinstance(key, _RunKey) else key
        owner = (pid[i], y[i])
        if record in owners and owners[record] != owner:
            raise ValueError(f"Mixed patient IDs or labels within recording {record!r}.")
        owners[record] = owner
        groups.setdefault(key, []).append(i)
    out = [[] for _ in features]
    out_y, out_pid, out_fid = [], [], []
    for key, rows in groups.items():
        record = key.record if isinstance(key, _RunKey) else key
        patient, label = owners[record]
        rows = np.asarray(rows, dtype=np.intp)
        for start, stop in _window_ranges(len(rows), seq_len, stride, pad_last):
            use = rows[start:stop]
            if len(use) < seq_len:
                use = np.pad(use, (0, seq_len - len(use)), mode="edge")
            for col, arr in zip(out, features):
                col.append(arr[use])
            out_y.append(label)
            out_pid.append(patient)
            out_fid.append(record)
    if not out_y:
        raise RuntimeError("No sequences: check length, stride and continuous run lengths.")
    return (*(np.stack(col).astype(np.float32, copy=False) for col in out),
            np.asarray(out_y, dtype=np.int64), np.asarray(out_pid, dtype=object),
            np.asarray(out_fid, dtype=object))


def count_sequences_from_n_epochs(n_epochs: int, seq_len: int, stride: int, pad_last: bool) -> int:
    return sum(1 for _ in _window_ranges(int(n_epochs), seq_len, stride, pad_last))


def estimate_max_sequences_per_pid(files, seq_len, stride, pad_last):
    pid2count, fid2count = {}, {}
    for fp in files:
        with np.load(fp, allow_pickle=False) as d:
            _, patient, record = _identity(fp, d)
            runs = _runs(d, len(d["psd"]))
        if record in fid2count:
            raise ValueError(f"Duplicate record_id {record!r}.")
        count = sum(count_sequences_from_n_epochs(b - a, seq_len, stride, pad_last)
                    for a, b in runs)
        fid2count[record] = count
        pid2count[patient] = pid2count.get(patient, 0) + count
    stats = {}
    for name, values in (("pid", list(pid2count.values())), ("fid", list(fid2count.values()))):
        stats[name + "_min"] = min(values, default=0)
        stats[name + "_med"] = int(np.median(values)) if values else 0
        stats[name + "_max"] = max(values, default=0)
        stats["n_" + name] = len(values)
    return stats["pid_max"], stats, pid2count


# ---------------------------------------------------------------------------
# Functions merged from screened_data.py
# ---------------------------------------------------------------------------

@dataclass
class Record:
    path: Path
    label: int
    patient: str
    record: str
    arrays: tuple
    spans: list
    source: str


def add_common_arguments(parser: argparse.ArgumentParser):
    """Add shared CLI options used by the training script."""
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mcs-dir", type=Path, default=None)
    parser.add_argument("--uws-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def get_device(choice="auto"):
    import torch
    if choice in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu.")
    return choice


def load_config(path=DEFAULT_CONFIG):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    required = ("data", "model", "sequence", "features", "training", "threshold")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError("Missing configuration sections: " + ", ".join(missing))
    if int(cfg["model"].get("num_classes", 2)) != 2:
        raise ValueError("Class encoding must be UWS=0 and MCS=1.")
    if int(cfg["sequence"]["seq_len"]) < 1 or int(cfg["sequence"]["stride"]) < 1:
        raise ValueError("seq_len and stride must be positive integers.")
    if int(cfg["model"]["chans"]) != len(cfg["features"]["ch_names"]):
        raise ValueError("Model channel count disagrees with features.ch_names.")
    if int(cfg["model"]["bands"]) != len(cfg["features"]["band_names"]):
        raise ValueError("Model band count disagrees with features.band_names.")
    return cfg


def _read_record(path, cfg):
    global PATIENT_MAP_CSV, MISSING_SUBJECT_ID
    PATIENT_MAP_CSV = cfg.get("data", {}).get("patient_map_csv") or None
    MISSING_SUBJECT_ID = "one_file_per_patient" if cfg.get("one_file_per_patient", True) else "require_mapping"
    chans, bands = int(cfg["model"]["chans"]), int(cfg["model"]["bands"])
    arrays = load_frames_raw(str(path), chans=chans, bands=bands)
    with np.load(path, allow_pickle=False) as z:
        for key, wanted in cfg["features"].items():
            if key not in z:
                print(f"[WARN] {path.name} lacks metadata {key}; verify the feature-generation pipeline.")
            elif not np.array_equal(np.asarray(z[key]), np.asarray(wanted)):
                raise ValueError(f"{key} disagrees with YAML; NPZ contains {np.asarray(z[key]).tolist()}.")
        source = _scalar_text(z, "source_sha256")
        n = len(arrays[0])
        runs = _runs(z, n)
        epoch_indices = np.asarray(z["epoch_indices"]) if "epoch_indices" in z else np.arange(n)
    spans = []
    for first, last in runs:
        for lo, hi in _window_ranges(last - first, **cfg["sequence"]):
            spans.append((int(epoch_indices[first + lo]), int(epoch_indices[first + hi - 1])))
    if not spans:
        raise ValueError("No valid sequences; check epoch_indices and sequence configuration.")
    return Record(Path(path), int(arrays[4][0]), str(arrays[5][0]),
                  str(arrays[6][0].record if isinstance(arrays[6][0], _RunKey) else arrays[6][0]),
                  arrays, spans, source)


def read_records(cfg, *, mcs_dir=None, uws_dir=None, sample=None):
    """Read and validate NPZ records. No normalization is fitted in this function."""
    if sample is not None:
        candidates = [(Path(sample), None)]
    else:
        mcs_dir = mcs_dir or cfg.get("data", {}).get("mcs_dir")
        uws_dir = uws_dir or cfg.get("data", {}).get("uws_dir")
        if not mcs_dir or not uws_dir:
            raise ValueError("Set data.mcs_dir and data.uws_dir in YAML or pass both directory arguments.")
        candidates = []
        for folder, label in ((mcs_dir, 1), (uws_dir, 0)):
            files = list_npz_files(str(folder))
            print(f"[{'MCS' if label else 'UWS'}] {len(files)} files: {folder}", flush=True)
            candidates.extend((Path(fp), label) for fp in files)
    if not candidates:
        raise ValueError("No NPZ files found in the specified directories.")

    result, errors = [], []
    patients, records, sources = set(), set(), {}
    for path, expected in candidates:
        try:
            if not path.is_file() or path.suffix.lower() != ".npz":
                raise ValueError("Input must be an existing NPZ file.")
            obj = _read_record(path, cfg)
            if expected is not None and obj.label != expected:
                raise ValueError("Label conflicts with its configured MCS/UWS directory.")
            if obj.record in records:
                raise ValueError(f"Duplicate record_id {obj.record!r}.")
            if obj.patient in patients:
                raise ValueError(f"Duplicate patient_id {obj.patient!r}; current configuration expects one NPZ per patient.")
            if obj.source and obj.source in sources:
                raise ValueError(f"Source hash duplicates {sources[obj.source]}.")
            patients.add(obj.patient)
            records.add(obj.record)
            if obj.source:
                sources[obj.source] = path.name
            result.append(obj)
        except (OSError, ValueError, RuntimeError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            errors.append(f"{path}: {exc}")
    if errors:
        raise ValueError(f"{len(errors)} input file(s) failed validation:\n" + "\n".join(errors))
    counts = [len(r.spans) for r in result]
    print(f"[INPUT] patients={len(result)} epochs={sum(len(r.arrays[0]) for r in result)} "
          f"sequences={sum(counts)} sequences/patient={min(counts)}..{max(counts)}", flush=True)
    if len({r.label for r in result}) < 2:
        print("[WARN] Only one diagnostic class is present; ROC-AUC cannot be calculated.")
    return result


def join_frames(records):
    if not records:
        raise ValueError("The selected patient/record list is empty.")
    return tuple(np.concatenate(parts, axis=0)
                 for parts in zip(*(record.arrays for record in records)))


def make_sequences(records, cfg, normalizer, joined=None):
    """Apply a previously fitted normalizer and construct sequences per record.

    For cross-validation, fit `normalizer` on training records only, then pass
    that same object for both training and held-out records.
    """
    raw = join_frames(records) if joined is None else joined
    features = normalizer.transform(*raw[:4]) if normalizer is not None else raw[:4]
    if not all(np.isfinite(arr).all() for arr in features):
        raise ValueError("Input features contain NaN or Inf after normalization.")
    arrays = pack_sequences_by_file(*features, *raw[4:], **cfg["sequence"])
    details = {"npz_file": [], "sequence_no": [], "first_epoch": [], "last_epoch": []}
    expected = []
    for record in records:
        for i, (start, stop) in enumerate(record.spans, 1):
            expected.append(record.record)
            details["npz_file"].append(record.path.name)
            details["sequence_no"].append(i)
            details["first_epoch"].append(start)
            details["last_epoch"].append(stop)
    if arrays[6].tolist() != expected:
        raise ValueError("Sequence order/count does not match the source records.")
    return arrays, details


def read_for_args(args, cfg):
    return read_records(cfg, mcs_dir=getattr(args, "mcs_dir", None),
                        uws_dir=getattr(args, "uws_dir", None),
                        sample=getattr(args, "sample", None))
