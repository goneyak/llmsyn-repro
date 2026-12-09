"""Offline generation regression tests: invented fixtures, mocked Responses API."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from src.generation import generate_variants as gen


def fixtures(n=100):
    demo = pd.DataFrame({
        "AGE": list(range(20, 20 + n)),
        "LANGUAGE": "ENGL",
        "RELIGION": "OTHER",
        "MARITAL_STATUS": "SINGLE",
        "ETHNICITY": "UNKNOWN",
        "INSURANCE": "Private",
        "HOSPITAL_EXPIRE_FLAG": 0,
    })
    diag = demo.assign(MAIN_DIAGNOSIS="486")
    comorb = diag.assign(COMORBIDITIES="[]")
    proc = comorb.assign(PROCEDURES="[]")
    return [demo, diag, comorb, proc]


def mock_client(frames):
    client = Mock()
    client.responses.create.side_effect = [
        SimpleNamespace(output_text=df.to_csv(index=False)) for df in frames
    ]
    return client


class GenerationTests(unittest.TestCase):
    def test_csv_fences_column_order_and_extra_columns(self):
        text = "```csv\nB,A,EXTRA\n2,1,x\n```"
        frame = gen.require_csv(text, ["A", "B"], expected_rows=1)
        self.assertEqual(frame.to_dict("records"), [{"A": 1, "B": 2, "EXTRA": "x"}])

    def test_csv_missing_column(self):
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            gen.require_csv("A\n1\n", ["A", "B"])

    def test_csv_wrong_row_count(self):
        with self.assertRaisesRegex(ValueError, "Expected 100 rows, got 1"):
            gen.require_csv("A\n1\n", ["A"], expected_rows=100)

    @patch.object(gen.time, "sleep")
    def test_retry_backoff(self, sleep):
        client = Mock()
        client.responses.create.side_effect = [
            RuntimeError("temporary"), RuntimeError("temporary"),
            SimpleNamespace(output_text="ok"),
        ]
        self.assertEqual(gen.call_api(client, "prompt"), "ok")
        self.assertEqual(client.responses.create.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

    @patch.object(gen.time, "sleep")
    def test_retry_exhaustion(self, sleep):
        client = Mock()
        client.responses.create.side_effect = RuntimeError("failed")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            gen.call_api(client, "prompt", max_retries=2)
        self.assertEqual(client.responses.create.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_invalid_retry_count(self):
        client = Mock()
        with self.assertRaises(ValueError):
            gen.call_api(client, "prompt", max_retries=0)
        client.responses.create.assert_not_called()

    def test_external_gate_blocks_before_client_creation(self):
        with patch.dict(gen.os.environ, {"LLMSYN_EXTERNAL_INPUTS_CLEARED": "0"}):
            with patch.object(gen, "OpenAI") as client:
                with self.assertRaisesRegex(RuntimeError, "External generation disabled"):
                    gen.main()
                client.assert_not_called()

    def test_all_variants_mock_pipeline(self):
        priors = {"mortality_rate": 0.1, "demographics": {"LANGUAGE": {"ENGL": 1.0}}}
        prompt_dir = Path(gen.__file__).resolve().parents[2] / "prompts"
        frames = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            for variant in ("full", "prior", "base"):
                with self.subTest(variant=variant):
                    out = Path(tmp) / f"{variant}.csv"
                    client = mock_client(frames)
                    gen.generate_variant(client, variant, priors, "486,Example", "123,Example", out, prompt_dir)
                    self.assertEqual(client.responses.create.call_count, 4)
                    calls = client.responses.create.call_args_list
                    self.assertTrue(all(c.kwargs["model"] == "gpt-5.1" for c in calls))
                    self.assertIn("AGE,LANGUAGE", calls[1].kwargs["input"])
                    self.assertIn("MAIN_DIAGNOSIS", calls[2].kwargs["input"])
                    self.assertIn("COMORBIDITIES", calls[3].kwargs["input"])
                    pd.testing.assert_frame_equal(pd.read_csv(out), pd.read_csv(__import__("io").StringIO(frames[-1].to_csv(index=False))))

    def test_bad_intermediate_count_leaves_existing_output_intact(self):
        frames = fixtures()
        frames[1] = frames[1].iloc[:-1]
        client = mock_client(frames)
        prompt_dir = Path(gen.__file__).resolve().parents[2] / "prompts"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "existing.csv"
            out.write_text("historical result\n")
            with self.assertRaisesRegex(ValueError, "Expected 100 rows, got 99"):
                gen.generate_variant(client, "base", {}, "486,Example", "123,Example", out, prompt_dir)
            self.assertEqual(client.responses.create.call_count, 2)
            self.assertEqual(out.read_text(), "historical result\n")


if __name__ == "__main__":
    unittest.main()
