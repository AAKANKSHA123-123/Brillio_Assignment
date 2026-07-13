"""CLI: run evaluation harness."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bootstrap import AppServices
from src.config import REPORTS_DIR
from src.evaluation.runner import run_full_evaluation


def main() -> None:
    services = AppServices()
    services.bootstrap()
    report = run_full_evaluation(
        services.repository,
        services.eval_queries_path,
        hybrid_service=services.hybrid,
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"eval_{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["report_path"] = str(path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
