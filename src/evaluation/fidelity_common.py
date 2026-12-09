"""Shared legacy fidelity helpers; do not change historical metric definitions."""
import ast
from pathlib import Path
import pandas as pd


def count_list(col):
    def _count(x):
        if isinstance(x, list):
            return len(x)
        if pd.isna(x):
            return 0
        s = str(x).strip()
        if s == "":
            return 0
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    return len(parsed)
            except Exception:
                return 1
        return 1
    return col.apply(_count)


def resolve_rerun_dir(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if path == (base_dir / "outputs" / "eval").resolve():
        raise ValueError("Historical fidelity output directory is reserved; use a separate rerun directory")
    path.mkdir(parents=True, exist_ok=True)
    return path
