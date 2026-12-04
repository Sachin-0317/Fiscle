"""Write docs\\results.md from the result files: python scripts\\make_report.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.evaluation.report import build_markdown  # noqa: E402


def main() -> None:
    cfg = load_settings()
    text = build_markdown(ROOT / "results", ROOT / cfg["paths"]["synthetic_dir"], [ROOT / "data" / "synthetic_v2"])
    out = ROOT / "docs" / "results.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
