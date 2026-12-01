"""
Leave-one-subject-out (LOSO) evaluation for Gender, Height and Weight.

Why: the 80/20 random split in train_model.py / train_model_numeric.py puts segments
of the same person (the same session) into both the training and the test set, so the
reported scores measure "recognising the session" rather than generalising to a new
person (Saeb et al. 2017). Here every fold holds out ALL segments of one person.

Protocol (per fold, groups = person_id, sklearn LeaveOneGroupOut):
  * StandardScaler for features is fitted on the training persons only.
  * For Height/Weight the target is standardised with the training-fold mean/std
    (also fitted on training persons only) and de-standardised for prediction.
  * A fresh BRICSModel is trained with the same hyperparameters as the main training.

Reported:
  * Gender  - segment-level accuracy / balanced accuracy and person-level accuracy
              (majority vote of segment predictions, N = number of persons),
              plus the majority-class baseline of the training persons.
  * Height / Weight - segment-level RMSE and MAE, person-level RMSE (mean of segment
              predictions per person), compared to the baseline that predicts the mean
              label of the training persons (each person weighted once).

Run from the repo root:
    python -m model.model.evaluate_loso Gender
    python -m model.model.evaluate_loso Height
    python -m model.model.evaluate_loso Weight
"""

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .brics_model import BRICSModel
from .hyperparameters import BATCH_SIZE, EPOCHS, LEARNING_RATE

SUPPORTED_TYPES = ("Gender", "Height", "Weight")
GENDER_NAMES = {0: "male", 1: "female"}
DEFAULT_PLOT_PATH = Path("confusion_matrix.jpg")  # the UI displays this file
DEFAULT_REPORT_DIR = Path("./results/loso")


@dataclass
class LOSOResult:
    training_type: str
    summary: dict
    segment_true: np.ndarray
    segment_pred: np.ndarray
    groups: np.ndarray
    person_table: list = field(default_factory=list)

    def summary_text(self) -> str:
        return "\n".join(f"{k}: {_fmt(v)}" for k, v in self.summary.items())


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------- data

def parse_record(record: str) -> list:
    # same flattening as parse_features.parse_record (kept local so this module does not
    # import brics_toolkit through model.data_containers)
    feature_vector = []
    for val in json.loads(record).values():
        if isinstance(val, list):
            feature_vector.extend(val)
        else:
            feature_vector.append(val)
    return feature_vector

def load_unscaled_features(features_dir: Path, training_type: str):
    """Reads feature files WITHOUT scaling (scaling must happen inside each fold).

    Returns X (n_segments, n_features), y (n_segments,), groups (person_id per segment).
    """
    data, labels, groups = [], [], []
    for file in sorted(os.scandir(features_dir), key=lambda f: f.name):
        if not file.is_file():
            continue
        with open(file, "r") as f:
            metadata = json.loads(f.readline())
            if training_type == "Gender":
                label = 1 if metadata["gender"] == "female" else 0
            else:
                label = float(metadata[training_type.lower()])
            for record in f:
                if not record.strip():
                    continue
                data.append(parse_record(record))
                labels.append(label)
                groups.append(metadata["person_id"])
    return np.asarray(data, dtype=np.float64), np.asarray(labels), np.asarray(groups)


# ----------------------------------------------------------------------- training

def _train_fold_model(X_train: np.ndarray, y_train: np.ndarray, n_outputs: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    model = BRICSModel(feature_count=X_train.shape[1], n_classes=n_outputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if n_outputs == 1:
        criterion = nn.MSELoss()
        y_tensor = torch.tensor(y_train, dtype=torch.float32)
    else:
        criterion = nn.CrossEntropyLoss()
        y_tensor = torch.tensor(y_train, dtype=torch.long)

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), y_tensor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(EPOCHS):
        for features, targets in loader:
            optimizer.zero_grad()
            outputs = model(features)
            if n_outputs == 1:
                outputs = outputs.squeeze(-1)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def _person_means(values: np.ndarray, groups: np.ndarray) -> dict:
    return {p: float(np.mean(values[groups == p])) for p in np.unique(groups)}


# --------------------------------------------------------------------- evaluation

def evaluate_loso(training_type: str, features_dir: Path = Path("./data/features"),
                  seed: int = 0, verbose: bool = True) -> LOSOResult:
    if training_type not in SUPPORTED_TYPES:
        raise ValueError(f"LOSO evaluation supports {SUPPORTED_TYPES}, got {training_type!r} "
                         "(identification cannot be evaluated on unseen persons).")

    X, y, groups = load_unscaled_features(features_dir, training_type)
    is_classification = training_type == "Gender"
    logo = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(X, y, groups)

    seg_pred = np.zeros(len(y), dtype=np.float64)
    seg_prob_female = np.full(len(y), np.nan)
    seg_baseline = np.zeros(len(y), dtype=np.float64)

    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        test_person = groups[test_idx][0]

        scaler = StandardScaler().fit(X[train_idx])          # train persons only
        X_train = scaler.transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])

        # per-person label of training persons (each person counted once)
        train_person_labels = np.array(list(_person_means(y[train_idx].astype(float), groups[train_idx]).values()))

        if is_classification:
            model = _train_fold_model(X_train, y[train_idx].astype(int), n_outputs=2, seed=seed + fold)
            with torch.no_grad():
                probs = torch.softmax(model(torch.tensor(X_test, dtype=torch.float32)), dim=1).numpy()
            seg_pred[test_idx] = probs.argmax(axis=1)
            seg_prob_female[test_idx] = probs[:, 1]
            # majority class among training persons
            seg_baseline[test_idx] = 1 if np.mean(train_person_labels) > 0.5 else 0
        else:
            y_mean, y_std = y[train_idx].mean(), y[train_idx].std()
            y_std = y_std if y_std > 0 else 1.0
            model = _train_fold_model(X_train, (y[train_idx] - y_mean) / y_std, n_outputs=1, seed=seed + fold)
            with torch.no_grad():
                out = model(torch.tensor(X_test, dtype=torch.float32)).squeeze(-1).numpy()
            seg_pred[test_idx] = out * y_std + y_mean
            seg_baseline[test_idx] = train_person_labels.mean()

        if verbose:
            print(f"[LOSO {training_type}] fold {fold + 1}/{n_folds} "
                  f"(test person: {test_person}, {len(test_idx)} segments) done")

    if is_classification:
        result = _summarise_gender(y.astype(int), seg_pred.astype(int), seg_prob_female,
                                   seg_baseline.astype(int), groups)
    else:
        result = _summarise_regression(training_type, y.astype(float), seg_pred, seg_baseline, groups)

    result.summary = {"n_persons": int(n_folds), "n_segments": int(len(y)), **result.summary}
    if verbose:
        print(f"\n===== LOSO results: {training_type} =====")
        print(result.summary_text())
    return result


def _summarise_gender(y, pred, prob_female, baseline, groups) -> LOSOResult:
    person_table = []
    for p in np.unique(groups):
        mask = groups == p
        votes_female = int(pred[mask].sum())
        votes_male = int(mask.sum()) - votes_female
        if votes_female != votes_male:
            person_pred = int(votes_female > votes_male)
        else:  # tie -> mean predicted probability of "female"
            person_pred = int(prob_female[mask].mean() > 0.5)
        person_table.append({
            "person_id": p,
            "true": GENDER_NAMES[int(y[mask][0])],
            "pred": GENDER_NAMES[person_pred],
            "votes_male": votes_male,
            "votes_female": votes_female,
            "segment_accuracy": float((pred[mask] == y[mask]).mean()),
            "baseline_pred": GENDER_NAMES[int(baseline[mask][0])],
        })
    p_true = np.array([1 if r["true"] == "female" else 0 for r in person_table])
    p_pred = np.array([1 if r["pred"] == "female" else 0 for r in person_table])
    p_base = np.array([1 if r["baseline_pred"] == "female" else 0 for r in person_table])

    summary = {
        "segment_accuracy": float((pred == y).mean()),
        "segment_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "person_accuracy (majority vote)": float((p_pred == p_true).mean()),
        "person_balanced_accuracy": float(balanced_accuracy_score(p_true, p_pred)),
        "person_correct": f"{int((p_pred == p_true).sum())}/{len(p_true)}",
        "baseline_person_accuracy (majority class of training persons)": float((p_base == p_true).mean()),
        "baseline_segment_accuracy": float((baseline == y).mean()),
    }
    return LOSOResult("Gender", summary, y, pred, groups, person_table)


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _summarise_regression(training_type, y, pred, baseline, groups) -> LOSOResult:
    person_table = []
    for p in np.unique(groups):
        mask = groups == p
        person_table.append({
            "person_id": p,
            "true": float(y[mask][0]),
            "pred_mean": float(pred[mask].mean()),
            "pred_std": float(pred[mask].std()),
            "baseline": float(baseline[mask][0]),
            "n_segments": int(mask.sum()),
        })
    p_true = np.array([r["true"] for r in person_table])
    p_pred = np.array([r["pred_mean"] for r in person_table])
    p_base = np.array([r["baseline"] for r in person_table])

    summary = {
        "segment_RMSE": _rmse(pred, y),
        "segment_MAE": float(np.mean(np.abs(pred - y))),
        "baseline_segment_RMSE (mean of training persons)": _rmse(baseline, y),
        "person_RMSE (mean of segment predictions)": _rmse(p_pred, p_true),
        "person_MAE": float(np.mean(np.abs(p_pred - p_true))),
        "baseline_person_RMSE": _rmse(p_base, p_true),
    }
    return LOSOResult(training_type, summary, y, pred, groups, person_table)


# ------------------------------------------------------------------------ outputs

def plot_loso_result(result: LOSOResult, path: Path = DEFAULT_PLOT_PATH, show: bool = False) -> Path:
    s = result.summary
    if result.training_type == "Gender":
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        ConfusionMatrixDisplay(confusion_matrix(result.segment_true, result.segment_pred, labels=[0, 1]),
                               display_labels=["male", "female"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
        axes[0].set_title(f"LOSO segments\nacc {s['segment_accuracy']*100:.1f}%, "
                          f"bal. acc {s['segment_balanced_accuracy']*100:.1f}%")
        p_true = [r["true"] for r in result.person_table]
        p_pred = [r["pred"] for r in result.person_table]
        ConfusionMatrixDisplay(confusion_matrix(p_true, p_pred, labels=["male", "female"]),
                               display_labels=["male", "female"]).plot(ax=axes[1], cmap="Greens", colorbar=False)
        axes[1].set_title(f"LOSO persons (majority vote, N={len(p_true)})\nacc {s['person_accuracy (majority vote)']*100:.1f}%, "
                          f"baseline {s['baseline_person_accuracy (majority class of training persons)']*100:.1f}%")
    else:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(result.segment_true, result.segment_pred, alpha=0.4, s=15, label="segments")
        p_true = [r["true"] for r in result.person_table]
        p_pred = [r["pred_mean"] for r in result.person_table]
        ax.scatter(p_true, p_pred, color="red", marker="x", s=60, label="persons (mean)")
        lo = min(min(p_true), result.segment_pred.min())
        hi = max(max(p_true), result.segment_pred.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="perfect prediction")
        ax.set_xlabel(f"Actual {result.training_type.lower()}")
        ax.set_ylabel(f"Predicted {result.training_type.lower()}")
        ax.set_title(f"LOSO {result.training_type}: RMSE {s['segment_RMSE']:.2f} "
                     f"(baseline {s['baseline_segment_RMSE (mean of training persons)']:.2f})\n"
                     f"person RMSE {s['person_RMSE (mean of segment predictions)']:.2f} "
                     f"(baseline {s['baseline_person_RMSE']:.2f})")
        ax.legend(loc="best")
        ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return path


def save_loso_report(result: LOSOResult, out_dir: Path = DEFAULT_REPORT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"loso_{result.training_type.lower()}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"training_type": result.training_type,
                   "protocol": "LeaveOneGroupOut, groups=person_id, scaler fitted on training fold",
                   "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                   "summary": result.summary, "persons": result.person_table}, f, indent=2, ensure_ascii=False)
    return path


def run_loso(training_type: str, plot_path: Path = DEFAULT_PLOT_PATH, seed: int = 0) -> LOSOResult:
    result = evaluate_loso(training_type, seed=seed)
    plot_loso_result(result, plot_path)
    report = save_loso_report(result)
    print(f"Report saved to {report}, plot saved to {plot_path}")
    return result


if __name__ == "__main__":
    matplotlib.use("Agg")
    types = sys.argv[1:] or list(SUPPORTED_TYPES)
    for t in types:
        run_loso(t, plot_path=Path(f"loso_{t.lower()}.jpg"))
