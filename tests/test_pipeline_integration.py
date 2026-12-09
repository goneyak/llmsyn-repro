"""Exercise the real evaluation CLIs with entirely invented, isolated data.

No historical artifacts, credentialed inputs, or LLM requests are used.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
VARIANTS = ("syn_full", "syn_base", "syn_prior")
FEATURES = [
    "AGE", "LANGUAGE_code", "ETHNICITY_code", "INSURANCE_code",
    "RELIGION_code", "MARITAL_STATUS_code", "OTHER_ICD_COUNT",
]
ARCHIVED = (
    "utility_mortality_simple.csv", "utility_respiratory_raw.csv",
    "utility_respiratory_summary.csv", "fidelity_ks.csv", "fidelity_mmd.csv",
)


def fixture(n, offset=0):
    """Deterministic invented records, with both labels represented."""
    rows = []
    for i in range(n):
        j = i + offset
        rows.append({
            "AGE": 20 + j % 70,
            "LANGUAGE": ("ENGLISH", "SPANISH")[j % 2],
            "ETHNICITY": ("GROUP_A", "GROUP_B")[j % 2],
            "INSURANCE": ("PLAN_A", "PLAN_B")[j % 2],
            "RELIGION": ("GROUP_A", "GROUP_B")[j % 2],
            "MARITAL_STATUS": ("SINGLE", "MARRIED")[j % 2],
            "HOSPITAL_EXPIRE_FLAG": int(j % 4 == 0),
            "MAIN_DIAGNOSIS": ("486", "25000")[j % 2],
            "COMORBIDITIES": repr(["4019"] if j % 3 else []),
            "PROCEDURES": repr(["9671"] if j % 5 else []),
        })
    return pd.DataFrame(rows)


class OfflinePipelineIntegrationTest(unittest.TestCase):
    def test_evaluation_pipeline_without_external_data_or_api(self):
        with tempfile.TemporaryDirectory(prefix="llmsyn-integration-") as tmp:
            root = Path(tmp)
            # Copy only source code, never the repository's datasets or outputs.
            for module in ("preprocessing", "evaluation"):
                shutil.copytree(REPO / "src" / module, root / "src" / module,
                                ignore=shutil.ignore_patterns("__pycache__"))
            input_dir = root / "data" / "input"
            synthetic_dir = root / "outputs" / "synthetic"
            eval_dir = root / "outputs" / "eval"
            for directory in (input_dir, synthetic_dir, eval_dir):
                directory.mkdir(parents=True)
            # Verify that all evaluation CLIs preserve historical output paths.
            sentinel = b"archived result: do not overwrite\n"
            for name in ARCHIVED:
                (eval_dir / name).write_bytes(sentinel)

            real = fixture(240)
            real.insert(0, "SUBJECT_ID", [f"fixture_{i}" for i in range(len(real))])
            real.to_csv(input_dir / "real_mimic.csv", index=False)
            expected = {"real": real}
            for index, variant in enumerate(VARIANTS):
                expected[variant] = fixture(100, index * 11)
                expected[variant].to_csv(synthetic_dir / f"{variant}.csv", index=False)

            env = dict(os.environ, OPENAI_API_KEY="", LLMSYN_EXTERNAL_INPUTS_CLEARED="0")

            def cli(script, *args):
                result = subprocess.run(
                    [sys.executable, str(root / "src" / script), *args],
                    cwd=input_dir, env=env, capture_output=True, text=True,
                    timeout=240,
                )
                self.assertEqual(result.returncode, 0,
                    f"{script} failed:\n{result.stdout}\n{result.stderr}")

            cli("preprocessing/align_input_data.py")
            for cohort, frame in expected.items():
                csv = "real_mimic.csv" if cohort == "real" else f"{cohort}.csv"
                relative = f"data/processed/{csv}"
                aligned = pd.read_csv(root / relative)
                self.assertEqual(len(aligned), len(frame))
                self.assertTrue(aligned["PATIENT_ID"].is_unique)
                for task, script in (
                    ("mortality", "build_features_mortality.py"),
                    ("resp", "build_features_respiratory.py"),
                ):
                    prefix = f"outputs/eval/{cohort}_{task}"
                    cli(f"evaluation/{script}", "--input", relative, "--out-prefix", prefix)
                    x = np.load(root / f"{prefix}_X.npy", allow_pickle=False)
                    y = np.load(root / f"{prefix}_y.npy", allow_pickle=False)
                    names = pd.read_csv(root / f"{prefix}_feature_names.csv")
                    self.assertEqual(x.shape, (len(frame), len(FEATURES)))
                    self.assertTrue(np.isfinite(x).all())
                    self.assertEqual(names["feature_name"].tolist(), FEATURES)
                    labels = (frame["HOSPITAL_EXPIRE_FLAG"] if task == "mortality"
                              else frame["MAIN_DIAGNOSIS"].eq("486").astype(int))
                    np.testing.assert_array_equal(y, labels.to_numpy())

            cli("evaluation/eval_mortality.py")
            cli("evaluation/eval_utility_respiratory.py")
            args = ["--real-path", "data/processed/real_mimic.csv"]
            for variant in VARIANTS:
                args.extend(["--dataset", f"{variant}=data/processed/{variant}.csv"])
            cli("evaluation/fidelity_ks.py", *args)
            cli("evaluation/fidelity_mmd.py", *args, "--sample-size", "120")
            out = eval_dir / "reruns" / "legacy"
            groups = {"REAL_train_REAL_test"}
            for variant in VARIANTS:
                groups.add(f"FS_{variant}_train_SYN_test_REAL")
                groups.add(f"DA_{variant}_train_REALsub+SYN_test_REAL")

            for name in ARCHIVED[:2]:
                metrics = pd.read_csv(out / name)
                self.assertEqual(list(metrics.columns), ["name", "ACC", "AUROC", "seed"])
                self.assertEqual(set(metrics["name"]), groups)
                self.assertEqual(len(metrics), 70)
                for _, group in metrics.groupby("name"):
                    self.assertEqual(sorted(group["seed"]), list(range(10)))
                self.assertTrue(metrics[["ACC", "AUROC"]].apply(
                    lambda col: col.between(0, 1).all()).all())

            summary = pd.read_csv(out / "utility_respiratory_summary.csv").set_index("name")
            raw = pd.read_csv(out / "utility_respiratory_raw.csv").groupby("name")
            self.assertEqual(set(summary.index), groups)
            for metric in ("ACC", "AUROC"):
                for agg in ("mean", "std"):
                    pd.testing.assert_series_equal(
                        summary[f"{metric}_{agg}"].sort_index(),
                        raw[metric].agg(agg).sort_index(),
                        check_names=False, check_exact=False, atol=1e-10, rtol=1e-10,
                    )

            marginal = pd.read_csv(out / "fidelity_ks.csv")
            self.assertEqual(len(marginal), 30)
            self.assertEqual(set(marginal["dataset"]), set(VARIANTS))
            for _, group in marginal.groupby("dataset"):
                self.assertEqual(group["metric_type"].value_counts().to_dict(), {"TVD": 7, "KS": 3})
            self.assertTrue(marginal["stat"].between(0, 1).all())
            self.assertTrue(marginal.loc[marginal["metric_type"] == "TVD", "pvalue"].isna().all())
            self.assertTrue(marginal.loc[marginal["metric_type"] == "KS", "pvalue"].between(0, 1).all())
            joint = pd.read_csv(out / "fidelity_mmd.csv")
            self.assertEqual(len(joint), 9)
            self.assertEqual(set(joint["dataset"]), set(VARIANTS))
            for _, group in joint.groupby("dataset"):
                self.assertEqual(set(group["pair"]), {"MAIN+PROC", "MAIN+COMORB", "COMORB+PROC"})
            self.assertTrue(np.isfinite(joint["MMD2"]).all())
            self.assertTrue(joint["MMD2"].between(-1e-10, 2 + 1e-10).all())
            for name in ARCHIVED:
                self.assertEqual((eval_dir / name).read_bytes(), sentinel)


if __name__ == "__main__":
    unittest.main()
