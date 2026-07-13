from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT.parent / "interview-assignment" / "dataset"
AUDIT_DIR = PROJECT_ROOT / "data" / "audit"
EVAL_QUERIES_PATH = PROJECT_ROOT / "eval" / "queries.yaml"
REPORTS_DIR = PROJECT_ROOT / "reports"
