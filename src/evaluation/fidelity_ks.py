import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from .fidelity_common import count_list, resolve_rerun_dir
else:
    from fidelity_common import count_list, resolve_rerun_dir
from scipy.stats import ks_2samp


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def tvd(series_a: pd.Series, series_b: pd.Series) -> float:
    """Total Variation Distance for nominal categorical distributions.

    TVD ∈ [0, 1].  0 means identical distributions; 1 means no overlap.
    TVD is the correct metric for unordered categories — unlike KS, it does
    not depend on an arbitrary encoding order.
    """
    all_cats = pd.Index(series_a.tolist() + series_b.tolist()).unique()
    p = series_a.value_counts(normalize=True)
    q = series_b.value_counts(normalize=True)
    return 0.5 * float(sum(abs(p.get(c, 0.0) - q.get(c, 0.0)) for c in all_cats))


def parse_args():
    p = argparse.ArgumentParser(
        description="Fidelity metrics (TVD for categorical, KS for numeric) between REAL and synthetic datasets."
    )
    p.add_argument("--real-path", required=True)
    p.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Synthetic dataset entry (repeatable). ex) --dataset syn_full=data/processed/syn_full.csv",
    )
    p.add_argument("--out-dir", default="outputs/eval/reruns/legacy")
    return p.parse_args()




def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parents[2]
    out_dir = resolve_rerun_dir(base_dir, args.out_dir)

    datasets = {}
    for item in args.dataset:
        name, path = item.split("=", 1)
        path_obj = Path(path.strip())
        if not path_obj.is_absolute():
            path_obj = base_dir / path_obj
        datasets[name.strip()] = path_obj

    real_path = Path(args.real_path)
    if not real_path.is_absolute():
        real_path = base_dir / real_path
    real_df = pd.read_csv(real_path, low_memory=False)

    ks_rows = []
    for name, path in datasets.items():
        if not path.exists():
            continue
        syn_df = pd.read_csv(path, low_memory=False)

        # ------------------------------------------------------------------
        # Categorical features → TVD (Total Variation Distance)
        # KS is inappropriate for unordered nominal variables because the
        # result depends on the arbitrary integer encoding order.
        # ------------------------------------------------------------------
        cat_cols = [
            "LANGUAGE", "RELIGION", "MARITAL_STATUS", "ETHNICITY",
            "INSURANCE", "HOSPITAL_EXPIRE_FLAG", "MAIN_DIAGNOSIS",
        ]
        for col in cat_cols:
            if col not in real_df.columns or col not in syn_df.columns:
                continue
            r = real_df[col].fillna("UNKNOWN").astype(str)
            s = syn_df[col].fillna("UNKNOWN").astype(str)
            if len(r) == 0 or len(s) == 0:
                continue
            stat = tvd(r, s)
            ks_rows.append({
                "dataset": name,
                "feature": col,
                "metric_type": "TVD",
                "stat": stat,
                "pvalue": None,
            })

        # ------------------------------------------------------------------
        # Numeric / count features → KS test (correct for ordered data)
        # ------------------------------------------------------------------
        real_df["OTHER_ICD_COUNT"] = count_list(real_df["COMORBIDITIES"])
        syn_df["OTHER_ICD_COUNT"] = count_list(syn_df["COMORBIDITIES"])
        proc_col_real = "PROCEDURES" if "PROCEDURES" in real_df.columns else "PROCEDURE"
        proc_col_syn = "PROCEDURES" if "PROCEDURES" in syn_df.columns else "PROCEDURE"
        real_df["PROCEDURE_COUNT"] = count_list(real_df[proc_col_real])
        syn_df["PROCEDURE_COUNT"] = count_list(syn_df[proc_col_syn])
        num_cols = ["AGE", "OTHER_ICD_COUNT", "PROCEDURE_COUNT"]
        for col in num_cols:
            if col not in real_df.columns or col not in syn_df.columns:
                continue
            r_vals = pd.to_numeric(real_df[col], errors="coerce").dropna()
            s_vals = pd.to_numeric(syn_df[col], errors="coerce").dropna()
            if len(r_vals) == 0 or len(s_vals) == 0:
                continue
            ks_stat, p_val = ks_2samp(r_vals, s_vals)
            ks_rows.append({
                "dataset": name,
                "feature": col,
                "metric_type": "KS",
                "stat": ks_stat,
                "pvalue": p_val,
            })

    out_csv = out_dir / "fidelity_ks.csv"
    if ks_rows:
        pd.DataFrame(ks_rows).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
