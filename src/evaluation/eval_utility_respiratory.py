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
    seeds = list(range(10))
    X_real = np.load(base_dir / "outputs" / "eval" / "real_resp_X.npy")
    y_real = np.load(base_dir / "outputs" / "eval" / "real_resp_y.npy")

    syn_files = {
        "syn_full": (base_dir / "outputs" / "eval" / "syn_full_resp_X.npy", base_dir / "outputs" / "eval" / "syn_full_resp_y.npy"),
        "syn_prior": (base_dir / "outputs" / "eval" / "syn_prior_resp_X.npy", base_dir / "outputs" / "eval" / "syn_prior_resp_y.npy"),
        "syn_base": (base_dir / "outputs" / "eval" / "syn_base_resp_X.npy", base_dir / "outputs" / "eval" / "syn_base_resp_y.npy"),
    }

    n_sample = 100
    rows = []
    for seed in seeds:
        train_idx, test_idx = legacy_split(y_real, seed, n_sample)

        X_real_sub = X_real[train_idx]
        y_real_sub = y_real[train_idx]
        X_test_real = X_real[test_idx]
        y_test_real = y_real[test_idx]

        rows.append(run_rf("REAL_train_REAL_test", X_real_sub, y_real_sub, X_test_real, y_test_real, seed))

        for name, (x_path, y_path) in syn_files.items():
            if not (os.path.exists(x_path) and os.path.exists(y_path)):
                print("missing", name)
                continue
            X_syn = np.load(x_path)
            y_syn = np.load(y_path)
            rows.append(run_rf(f"FS_{name}_train_SYN_test_REAL", X_syn, y_syn, X_test_real, y_test_real, seed))
            X_da = np.vstack([X_real_sub, X_syn])
            y_da = np.concatenate([y_real_sub, y_syn])
            rows.append(run_rf(f"DA_{name}_train_REALsub+SYN_test_REAL", X_da, y_da, X_test_real, y_test_real, seed))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "utility_respiratory_raw.csv", index=False)
    agg = df.groupby("name").agg(["mean", "std"])
    agg.columns = ["_".join(col) for col in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(out_dir / "utility_respiratory_summary.csv", index=False)
