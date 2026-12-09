"""Regression tests using invented rows only; no MIMIC files or LLM calls."""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


class PreprocessingRegressionTests(unittest.TestCase):
    def test_import_has_no_file_io(self):
        for name in ("build_priors", "align_input_data"):
            with patch("pandas.read_csv", side_effect=AssertionError("read on import")), \
                 patch("pathlib.Path.mkdir", side_effect=AssertionError("mkdir on import")):
                importlib.reload(importlib.import_module(f"src.preprocessing.{name}"))

    def test_legacy_prior_outputs(self):
        from src.preprocessing import build_priors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "data" / "input"
            inputs.mkdir(parents=True)
            pd.DataFrame([
                dict(SUBJECT_ID=1, HADM_ID=10, ADMITTIME="2100-01-01", ADMISSION_TYPE="EMERGENCY", HOSPITAL_EXPIRE_FLAG=0, LANGUAGE="ENGL"),
                dict(SUBJECT_ID=1, HADM_ID=11, ADMITTIME="2101-01-01", ADMISSION_TYPE="EMERGENCY", HOSPITAL_EXPIRE_FLAG=1, LANGUAGE="ENGL"),
                dict(SUBJECT_ID=2, HADM_ID=20, ADMITTIME="2100-01-01", ADMISSION_TYPE="ELECTIVE", HOSPITAL_EXPIRE_FLAG=0, LANGUAGE="SPAN"),
                dict(SUBJECT_ID=3, HADM_ID=30, ADMITTIME="2100-01-01", ADMISSION_TYPE="NEWBORN", HOSPITAL_EXPIRE_FLAG=0, LANGUAGE="ENGL"),
            ]).to_csv(inputs / "ADMISSIONS.csv", index=False)
            pd.DataFrame([
                dict(SUBJECT_ID=1, GENDER="F", DOB="2060-01-01"),
                dict(SUBJECT_ID=2, GENDER="M", DOB="2030-01-01"),
                dict(SUBJECT_ID=3, GENDER="M", DOB="2100-01-01"),
            ]).to_csv(inputs / "PATIENTS.csv", index=False)
            pd.DataFrame([
                dict(HADM_ID=10, ICD9_CODE="486"),
                dict(HADM_ID=11, ICD9_CODE="486"),
                dict(HADM_ID=20, ICD9_CODE="25000"),
                dict(HADM_ID=30, ICD9_CODE="999"),
            ]).to_csv(inputs / "DIAGNOSES_ICD.csv", index=False)
            pd.DataFrame([
                dict(ICD9_CODE="486", LONG_TITLE="Example A"),
                dict(ICD9_CODE="25000", LONG_TITLE="Example B"),
                dict(ICD9_CODE="999", LONG_TITLE="Excluded"),
            ]).to_csv(inputs / "D_ICD_DIAGNOSES.csv", index=False)
            build_priors.main(root)
            out = root / "data" / "priors"
            prior = json.loads((out / "prior.json").read_text())
            self.assertEqual(prior["mortality_rate"], 0.5)
            self.assertEqual(prior["top100_icd9_path"], "data/priors/top100_icd9.csv")
            self.assertEqual(prior["cohort"], "no_newborn_filter_first_admission")
            self.assertEqual(prior["demographics"]["LANGUAGE"], {"ENGL": 0.5, "SPAN": 0.5})
            self.assertEqual(prior["demographics"]["AGE_BIN"], {"35-49": 0.5, "65-79": 0.5})
            self.assertEqual(pd.read_csv(out / "top100_icd9.csv").to_dict("records"), [
                {"ICD9_CODE": 486, "COUNT": 2, "LONG_TITLE": "Example A"},
                {"ICD9_CODE": 25000, "COUNT": 1, "LONG_TITLE": "Example B"},
            ])

    def test_legacy_alignment_schema_and_values(self):
        from src.preprocessing import align_input_data as alignment

        frame = pd.DataFrame([{"AGE": 40, "LANGUAGE": "ENGL",
            "HOSPITAL_EXPIRE_FLAG": 0, "main_diagnosis": "486",
            "co-morbidities": "['25000']", "procedures": "[]"}])
        actual = alignment.normalize_df(frame, is_real=False, prefix="TEST_")
        self.assertEqual(list(actual.columns), alignment.OUT_COLS)
        self.assertEqual(actual.iloc[0].to_dict(), {
            "PATIENT_ID": "TEST_00001", "AGE": 40, "LANGUAGE": "ENGL",
            "RELIGION": "", "MARITAL_STATUS": "", "ETHNICITY": "",
            "INSURANCE": "", "HOSPITAL_EXPIRE_FLAG": 0,
            "MAIN_DIAGNOSIS": "486", "COMORBIDITIES": ["25000"],
            "PROCEDURES": [],
        })


if __name__ == "__main__":
    unittest.main()
