"""Legacy utility evaluation helpers. Preserve the historical experiment."""
import argparse
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


def run_rf(name, X_train, y_train, X_test, y_test, seed):
    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
    except ValueError:
        auc = np.nan
    print(name, acc, auc)
    return {"name": name, "ACC": acc, "AUROC": auc, "seed": seed}


def legacy_split(y_real, seed, n_sample=100):
    """Preserve historical RandomState calls, including the fallback behavior."""
    rng = np.random.RandomState(seed)
    pos = np.where(y_real == 1)[0]
    neg = np.where(y_real == 0)[0]
    n_pos = max(1, int(round(len(pos) / len(y_real) * n_sample)))
    n_neg = n_sample - n_pos

    train_pos = rng.choice(pos, size=min(n_pos, len(pos)), replace=False)
    train_neg = rng.choice(neg, size=min(n_neg, len(neg)), replace=False)
    train_idx = np.concatenate([train_pos, train_neg])

    rest = np.setdiff1d(np.arange(len(y_real)), train_idx)
    pos_rest = [i for i in rest if y_real[i] == 1]
    neg_rest = [i for i in rest if y_real[i] == 0]
    test_pos = rng.choice(pos_rest, size=min(n_pos, len(pos_rest)), replace=False) if pos_rest else []
    test_neg = rng.choice(neg_rest, size=min(n_neg, len(neg_rest)), replace=False) if neg_rest else []
    test_idx = np.array(list(test_pos) + list(test_neg))
    if len(test_idx) < n_sample:
        extra = rng.choice(np.arange(len(y_real)), size=n_sample - len(test_idx), replace=False)
        test_idx = np.concatenate([test_idx, extra])
    if np.intersect1d(train_idx, test_idx).size:
        warnings.warn("Legacy split overlaps train and test; results may be biased", RuntimeWarning)
    if len(np.unique(test_idx)) != len(test_idx):
        warnings.warn("Legacy test set contains duplicate rows", RuntimeWarning)
    return train_idx, test_idx


def rerun_output_dir(base_dir: Path):
    """Keep newly generated metrics separate from the archived research outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=base_dir / "outputs" / "eval" / "reruns" / "legacy")
    args = parser.parse_args()
    path = args.output_dir
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if path == (base_dir / "outputs" / "eval").resolve():
        parser.error("The historical evaluation output directory is read-only for reruns")
    path.mkdir(parents=True, exist_ok=True)
    return path
