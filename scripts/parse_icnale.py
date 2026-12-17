"""Convert ICNALE Written Essays (WE) text files into a tabular CSV dataset."""

import argparse
import csv
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "ICNALE_WE_2.6" / "WE_0_Unclassified_Unmerged"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "ICNALE_WE_2.6" / "processed.csv"

# WE filename rule from ICNALE_readme.txt:
# Module_Region_Task_StudentID_CEFR.txt (e.g. WE_CHN_PTJ0_001_B1_1.txt)
WE_FILENAME_RE = re.compile(
    r"^(?P<module>[A-Z]+)_(?P<region>[A-Z]+)_(?P<task>[A-Z0-9]+)_(?P<student_id>[0-9]+)_(?P<cefr>[A-Z0-9_]+)\.txt$"
)

FIELDNAMES = [
    "filename",
    "module",
    "region",
    "task",
    "student_id",
    "cefr",
    "text",
]


def parse_file(path: Path) -> dict[str, str]:
    """Parse metadata from an ICNALE WE filename and read its essay text."""
    match = WE_FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Filename does not match ICNALE WE convention: {path.name}")

    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    row = match.groupdict()
    row["filename"] = path.name
    row["text"] = text
    return row


def convert_icnale(input_dir: Path, output_path: Path) -> int:
    """Read all .txt essays in input_dir and write them to output_path as CSV."""
    txt_files = sorted(input_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for path in txt_files:
            writer.writerow(parse_file(path))

    return len(txt_files)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ICNALE Written Essays text files into a CSV file."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing flat ICNALE WE .txt files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to output CSV file (default: {DEFAULT_OUTPUT_PATH})",
    )
    args = parser.parse_args()

    count = convert_icnale(args.input_dir, args.output)
    print(f"Wrote {count} essays to {args.output}")


if __name__ == "__main__":
    main()
