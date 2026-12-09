import os
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from .utility_common import legacy_split, rerun_output_dir, run_rf
else:
    from utility_common import legacy_split, rerun_output_dir, run_rf


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    out_dir = rerun_output_dir(base_dir)

    X_real = np.load(base_dir / "outputs" / "eval" / "real_mortality_X.npy")
    y_real = np.load(base_dir / "outputs" / "eval" / "real_mortality_y.npy")

    syn_files = {
        "syn_full": (base_dir / "outputs" / "eval" / "syn_full_mortality_X.npy", base_dir / "outputs" / "eval" / "syn_full_mortality_y.npy"),
        "syn_base": (base_dir / "outputs" / "eval" / "syn_base_mortality_X.npy", base_dir / "outputs" / "eval" / "syn_base_mortality_y.npy"),
        "syn_prior": (base_dir / "outputs" / "eval" / "syn_prior_mortality_X.npy", base_dir / "outputs" / "eval" / "syn_prior_mortality_y.npy"),
    }

    seeds = list(range(10))
    n_sample = 100
    rows = []

    for seed in seeds:
        train_idx, test_idx = legacy_split(y_real, seed, n_sample)

        X_train = X_real[train_idx]
        y_train = y_real[train_idx]
        X_test = X_real[test_idx]
        y_test = y_real[test_idx]

        rows.append(run_rf("REAL_train_REAL_test", X_train, y_train, X_test, y_test, seed))

        for name, (x_path, y_path) in syn_files.items():
            if not (os.path.exists(x_path) and os.path.exists(y_path)):
                print("missing", name)
                continue
            X_syn = np.load(x_path)
            y_syn = np.load(y_path)

            rows.append(run_rf(f"FS_{name}_train_SYN_test_REAL", X_syn, y_syn, X_test, y_test, seed))

            X_da = np.vstack([X_train, X_syn])
            y_da = np.concatenate([y_train, y_syn])
            rows.append(run_rf(f"DA_{name}_train_REALsub+SYN_test_REAL", X_da, y_da, X_test, y_test, seed))

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "utility_mortality_simple.csv"), index=False)
    print("saved utility_mortality_simple.csv")
