"""Train BiMamba-ESCN with patient-wise cross-validation.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, TensorDataset

from dataset import (
    FoldNormalizer,
    ROOT,
    add_common_arguments,
    get_device,
    join_frames,
    load_config,
    make_sequences,
    read_for_args,
)
from utils.inference import (
    _get_model_class,
    export_for_prediction,
    predict_logits_batched,
)
from utils.metrics import compute_basic_metrics, select_threshold_youden_j
from utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--mode", choices=("cv", "final"), default="cv",
        help="cv: patient-wise cross-validation; final: fit one model on all supplied patients.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument(
        "--skip-vote-k", action="store_true",
        help="Skip optional repeated VOTE@K analysis; primary sequence/patient metrics are still computed.",
    )
    return parser.parse_args()


def _to_model_inputs(arrays):
    """Convert the four feature arrays [N,T,C,F] to CPU float tensors."""
    result = []
    for name, array in zip(("PSD", "DE", "PLV", "wPLI"), arrays[:4]):
        tensor = torch.as_tensor(np.asarray(array), dtype=torch.float32)
        if tensor.ndim != 4:
            raise ValueError(f"{name} must have shape [N,T,C,F], got {tuple(tensor.shape)}.")
        result.append(tensor)
    return result


def _predict(model, inputs, device, batch_size):
    logits = predict_logits_batched(
        model, *inputs, batch_size=int(batch_size), device=device
    )
    if not torch.isfinite(logits).all():
        raise ValueError("Model output contains NaN or Inf.")
    return logits


def _patient_level_results(test_arrays, details, logits, threshold, checkpoint_name):
    """Create sequence- and patient-level outputs.

    Sequence classification uses softmax argmax.
    Patient classification uses the training-fold Youden threshold followed by
    majority voting. Exact ties are assigned to UWS (class 0), as specified
    in the manuscript. Patient ROC-AUC uses mean sequence-level MCS probability.
    """
    y_seq = np.asarray(test_arrays[4], dtype=np.int64)
    patient_ids = np.asarray(test_arrays[5], dtype=object)
    record_ids = np.asarray(test_arrays[6], dtype=object)

    probs = torch.softmax(logits, dim=1).cpu().numpy()
    p_mcs = probs[:, 1]
    pred_seq = probs.argmax(axis=1).astype(np.int64)

    n = len(y_seq)
    if not (len(patient_ids) == len(record_ids) == len(p_mcs) == len(details["npz_file"]) == n):
        raise RuntimeError("Sequence predictions, labels, IDs and metadata have inconsistent lengths.")

    seq = pd.DataFrame({
        "patient_id": patient_ids.astype(str),
        "record_id": record_ids.astype(str),
        "npz_file": details["npz_file"],
        "sequence_no": details["sequence_no"],
        "first_epoch": details["first_epoch"],
        "last_epoch": details["last_epoch"],
        "reference": np.where(y_seq == 1, "MCS", "UWS"),
        "y_true": y_seq,
        "p_mcs": p_mcs,
        "p_uws": probs[:, 0],
        "sequence_prediction": np.where(pred_seq == 1, "MCS", "UWS"),
        "sequence_pred": pred_seq,
        "sequence_correct": (pred_seq == y_seq).astype(np.int64),
        "patient_threshold": float(threshold),
        "checkpoint": str(checkpoint_name),
    })

    patient_rows = []
    for patient_id, sub in seq.groupby("patient_id", sort=False):
        labels = sub["y_true"].unique()
        if len(labels) != 1:
            raise ValueError(f"Patient {patient_id!r} has mixed reference labels.")
        y_true = int(labels[0])
        votes = (sub["p_mcs"].to_numpy(dtype=float) >= float(threshold)).astype(np.int64)
        positive_votes = int(votes.sum())
        total_votes = int(len(votes))
        negative_votes = total_votes - positive_votes

        if positive_votes > total_votes / 2:
            y_pred = 1
        elif positive_votes < total_votes / 2:
            y_pred = 0
        else:
            # Manuscript rule: ties are assigned to UWS, not resolved by mean probability.
            y_pred = 0

        mean_probability = float(sub["p_mcs"].mean())
        patient_rows.append({
            "patient_id": str(patient_id),
            "reference": "MCS" if y_true == 1 else "UWS",
            "y_true": y_true,
            "prediction": "MCS" if y_pred == 1 else "UWS",
            "y_pred": y_pred,
            "n_sequences": total_votes,
            "mcs_votes": positive_votes,
            "uws_votes": negative_votes,
            "mean_p_mcs": mean_probability,
            "threshold": float(threshold),
            "correct": int(y_true == y_pred),
            "checkpoint": str(checkpoint_name),
        })

    patients = pd.DataFrame(patient_rows)
    seq_metrics = compute_basic_metrics(
        seq["y_true"].to_numpy(),
        seq["sequence_pred"].to_numpy(),
        y_prob=seq["p_mcs"].to_numpy(),
    )
    patient_metrics = compute_basic_metrics(
        patients["y_true"].to_numpy(),
        patients["y_pred"].to_numpy(),
        y_prob=patients["mean_p_mcs"].to_numpy(),
    )
    summary = {
        "threshold": float(threshold),
        "sequence_argmax": seq_metrics,
        "patient_vote": patient_metrics,
    }
    return seq, patients, summary


def fit_model(train_records, heldout_records, cfg, device, checkpoint_path):
    """Fit one model; all normalization statistics come from train_records only."""
    training_cfg = cfg["training"]

    # Fit normalization exclusively on the training patients in this fold.
    raw_train = join_frames(train_records)
    normalizer = FoldNormalizer.fit(*raw_train[:4])

    train_arrays, _ = make_sequences(
        train_records, cfg, normalizer, joined=raw_train
    )
    train_inputs = _to_model_inputs(train_arrays)
    train_labels = torch.as_tensor(train_arrays[4], dtype=torch.long)

    if len(heldout_records):
        test_arrays, test_details = make_sequences(
            heldout_records, cfg, normalizer
        )
        test_inputs = _to_model_inputs(test_arrays)
    else:
        test_arrays = test_details = test_inputs = None

    dataset = TensorDataset(*train_inputs, train_labels)
    loader = DataLoader(
        dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    model_class = _get_model_class()
    model = model_class(**cfg["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg["lr"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )

    epochs = int(training_cfg["epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0

        for batch in loader:
            *feature_batch, labels = [item.to(device) for item in batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*feature_batch)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(labels)
            total_examples += len(labels)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            message = (
                f"  Epoch {epoch:03d}/{epochs} "
                f"loss={total_loss / max(total_examples, 1):.5f}"
            )
            if test_inputs is not None:
                # Monitoring only; no early stopping or threshold selection on held-out data.
                val_logits = _predict(
                    model, test_inputs, device, training_cfg["val_batch_size"]
                )
                val_acc = (
                    val_logits.argmax(dim=1).cpu().numpy() == test_arrays[4]
                ).mean()
                message += f"  heldout_sequence_acc(argmax)={val_acc:.3f}"
            print(message, flush=True)

    # Select the patient-level threshold from in-sample training predictions only.
    train_logits = _predict(
        model, train_inputs, device, training_cfg["val_batch_size"]
    )
    train_prob_mcs = torch.softmax(train_logits, dim=1)[:, 1].cpu().numpy()
    threshold, threshold_stats = select_threshold_youden_j(
        train_arrays[4],
        train_prob_mcs,
        n_grid=int(cfg["threshold"]["grid_n"]),
        fallback=float(cfg["threshold"]["fallback"]),
    )
    if not np.isfinite(threshold_stats["J"]):
        print("[WARN] Youden's J is undefined on training predictions; using configured fallback threshold.")

    # Save weights, the fold-specific training normalizer, threshold and metadata together.
    export_for_prediction(
        checkpoint_path,
        model,
        normalizer,
        threshold,
        cfg=cfg,
        records=train_records,
    )

    print(
        f"[TRAIN] train_patients={len(train_records)} "
        f"train_sequences={len(train_arrays[4])} "
        f"threshold={threshold:.8f} J={threshold_stats['J']}",
        flush=True,
    )

    if test_arrays is None:
        return {
            "train_patients": len(train_records),
            "train_sequences": len(train_arrays[4]),
            "threshold": float(threshold),
            "threshold_method": (
                "youden_train" if np.isfinite(threshold_stats["J"]) else "fallback"
            ),
            "checkpoint": checkpoint_path.name,
        }

    # Held-out data are transformed using the training-fold normalizer only.
    heldout_logits = _predict(
        model, test_inputs, device, training_cfg["val_batch_size"]
    )
    seq, patients, summary = _patient_level_results(
        test_arrays, test_details, heldout_logits, threshold, checkpoint_path.name
    )
    seq["threshold"] = float(threshold)
    return seq, patients, summary, threshold_stats


def make_partitions(records, n_splits):
    """GroupKFold with patient IDs as groups; no patient crosses a fold."""
    if not 2 <= int(n_splits) <= len(records):
        raise ValueError(
            f"Need between 2 and number-of-patients ({len(records)}) folds; got {n_splits}."
        )
    groups = np.asarray([record.patient for record in records], dtype=object)
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    splits = list(
        GroupKFold(n_splits=int(n_splits)).split(
            np.arange(len(records)), labels, groups
        )
    )
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train_patients = set(groups[train_idx])
        test_patients = set(groups[test_idx])
        if train_patients & test_patients:
            raise RuntimeError(f"Patient leakage detected in fold {fold}.")
        if len(np.unique(labels[train_idx])) != 2:
            raise ValueError(f"Fold {fold} training partition contains only one class.")
        if len(np.unique(labels[test_idx])) != 2:
            print(f"[WARN] Fold {fold} held-out partition has one class; its ROC-AUC will be NaN.")
    return splits



def _vote_k_repeated_report(seq_df, k, threshold, n_repeat, seed):
    """Optional repeated subsampling analysis; exact vote ties are assigned UWS."""
    rng = np.random.default_rng(int(seed))
    groups = list(seq_df.groupby("patient_id", sort=False))
    values = {"acc": [], "prec": [], "rec": [], "spec": []}

    for _ in range(int(n_repeat)):
        y_true, y_pred = [], []
        for _, patient_rows in groups:
            labels = patient_rows["y_true"].unique()
            if len(labels) != 1:
                raise ValueError("Mixed reference labels within one patient.")
            probabilities = patient_rows["p_mcs"].to_numpy(dtype=float)
            if len(probabilities) == 0:
                continue
            k_eff = min(int(k), len(probabilities))
            selected = rng.choice(len(probabilities), size=k_eff, replace=False)
            votes = (probabilities[selected] >= float(threshold)).astype(np.int64)
            positives = int(votes.sum())
            if positives > k_eff / 2:
                prediction = 1
            elif positives < k_eff / 2:
                prediction = 0
            else:
                prediction = 0  # Manuscript tie rule: UWS.
            y_true.append(int(labels[0]))
            y_pred.append(prediction)

        result = compute_basic_metrics(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_pred, dtype=np.int64),
        )
        for key in values:
            values[key].append(float(result[key]))

    return {
        key: (
            float(np.mean(scores)),
            float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        )
        for key, scores in values.items()
    }

def cross_validate(records, cfg, device, output_dir, skip_vote_k=False):
    n_splits = int(cfg["training"]["n_splits"])
    splits = make_partitions(records, n_splits)

    sequence_outputs = []
    patient_outputs = []
    fold_rows = []
    vote_k_rows = []

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        print(
            f"\n[Fold {fold}/{len(splits)}] "
            f"train_patients={len(train_idx)} heldout_patients={len(test_idx)}",
            flush=True,
        )
        fold_checkpoint = output_dir / f"fold_{fold:02d}.pt"
        seq, patients, summary, threshold_stats = fit_model(
            [records[i] for i in train_idx],
            [records[i] for i in test_idx],
            cfg,
            device,
            fold_checkpoint,
        )
        seq.insert(0, "fold", fold)
        patients.insert(0, "fold", fold)
        sequence_outputs.append(seq)
        patient_outputs.append(patients)

        row = {
            "fold": fold,
            "train_patients": len(train_idx),
            "heldout_patients": len(test_idx),
            "sequences": len(seq),
            "threshold": summary["threshold"],
            "train_J": threshold_stats["J"],
        }
        for level in ("sequence_argmax", "patient_vote"):
            for metric_name, value in summary[level].items():
                row[f"{level}_{metric_name}"] = value
        fold_rows.append(row)

        print(
            f"  patient_acc={summary['patient_vote']['acc']:.4f} "
            f"patient_f1={summary['patient_vote']['f1']:.4f} "
            f"patient_auc={summary['patient_vote']['auc']}",
            flush=True,
        )

        if not skip_vote_k and "vote" in cfg:
            max_k = max(len(record.spans) for record in records)
            k_values = sorted({
                int(k) for k in cfg["vote"].get("k_base", [])
                if 1 <= int(k) <= max_k
            } | {max_k})
            repeats = int(cfg["vote"].get("repeat", 50))
            for k in k_values:
                report = _vote_k_repeated_report(
                    seq, k=k, threshold=summary["threshold"],
                    n_repeat=repeats, seed=2025 + fold * 1000 + k,
                )
                row_k = {"fold": fold, "k": k, "repeats": repeats}
                for metric_name, (mean_value, sd_value) in report.items():
                    row_k[metric_name] = mean_value
                    row_k[metric_name + "_repeat_sd"] = sd_value
                vote_k_rows.append(row_k)

    seq_oof = pd.concat(sequence_outputs, ignore_index=True)
    patient_oof = pd.concat(patient_outputs, ignore_index=True)

    expected_patients = {record.patient for record in records}
    if (
        patient_oof["patient_id"].duplicated().any()
        or set(patient_oof["patient_id"]) != expected_patients
        or len(seq_oof) != sum(len(record.spans) for record in records)
    ):
        raise RuntimeError("Out-of-fold outputs do not cover each patient and expected sequence exactly once.")

    seq_oof.rename(columns={"p_mcs": "prob_MCS"}).to_csv(
        output_dir / "sequence_oof.csv", index=False, encoding="utf-8-sig"
    )
    patient_oof.rename(columns={"mean_p_mcs": "mean_prob_MCS"}).to_csv(
        output_dir / "patient_oof.csv", index=False, encoding="utf-8-sig"
    )

    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(output_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")

    metric_columns = [
        column for column in fold_table.columns
        if column == "threshold" or column.startswith(("sequence_argmax_", "patient_vote_"))
    ]
    numeric = fold_table[metric_columns].apply(pd.to_numeric, errors="coerce")
    summary_table = pd.DataFrame({
        "mean": numeric.mean(),
        "sd": numeric.std(ddof=1),
        "valid_folds": numeric.count(),
    })
    summary_table.to_csv(
        output_dir / "cv_summary.csv", index_label="metric", encoding="utf-8-sig"
    )

    print(
        f"\n[{n_splits}-fold patient-wise GroupKFold] "
        f"T={cfg['sequence']['seq_len']} stride={cfg['sequence']['stride']}"
    )
    print(summary_table.round(5).to_string())

    if vote_k_rows:
        pd.DataFrame(vote_k_rows).to_csv(
            output_dir / "vote_at_k.csv", index=False, encoding="utf-8-sig"
        )


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.epochs is not None:
        cfg["training"]["epochs"] = int(args.epochs)
    if args.n_splits is not None:
        cfg["training"]["n_splits"] = int(args.n_splits)

    if int(cfg["training"]["epochs"]) < 1:
        raise ValueError("training.epochs must be at least 1.")

    if args.mcs_dir is not None:
        cfg["data"]["mcs_dir"] = str(args.mcs_dir.resolve())
    if args.uws_dir is not None:
        cfg["data"]["uws_dir"] = str(args.uws_dir.resolve())

    if int(cfg["sequence"]["seq_len"]) != int(cfg["sequence"]["stride"]):
        print(
            "[WARN] seq_len and stride differ. This is allowed by the code, "
            "but verify that it matches the intended experiment protocol.",
            flush=True,
        )

    device = get_device(args.device)
    set_seed(int(cfg["training"]["seed"]))

    records = read_for_args(args, cfg)
    labels = {record.label for record in records}
    if labels != {0, 1}:
        raise ValueError("Training requires both classes: UWS=0 and MCS=1.")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = ROOT / "outputs" / (
            args.mode + datetime.now().strftime("_%Y%m%d_%H%M%S")
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    config_copy = output_dir / "run_config.yaml"
    config_copy.write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    print(
        f"[TRAIN] mode={args.mode} device={device} output={output_dir.resolve()}",
        flush=True,
    )

    if args.mode == "final":
        final_path = output_dir / "final_model.pt"
        result = fit_model(records, [], cfg, device, final_path)
        (output_dir / "training.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        print(
            "Final model fitted on all supplied patients. "
            "This mode does not produce independent test performance."
        )
    else:
        cross_validate(records, cfg, device, output_dir, skip_vote_k=args.skip_vote_k)

    print(f"[DONE] {output_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, RuntimeError, EOFError) as error:
        sys.exit(f"[STOP] {error}")
