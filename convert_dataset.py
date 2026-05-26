"""
convert_dataset.py
------------------
One-time converter: eval_dataset.xlsx -> eval_dataset.json

Expected Excel structure:
  - Sheet: content_grounding
      Columns: pair_id, student_question, source_chunks, qa_output

  - Sheet: comprehension_support
      Columns: pair_id, topic_title, learner_pace, notes_file

  - Sheet: feedback_quality
      Columns: pair_id, overall_quiz_score, feedback_given

  - Sheet: personalization_quality
      Columns: pair_id, student_question, ltm_memories, qa_output

Note: ltm_memories should be a semicolon-separated string in Excel.
      It will be converted to a list during this conversion.
"""

import json
import pandas as pd
from pathlib import Path

EXCEL_PATH = Path(__file__).parent / "data" / "eval_dataset.xlsx"
OUTPUT_PATH = Path(__file__).parent / "data" / "eval_dataset.json"

SHEETS = [
    "content_grounding",
    "comprehension_support",
    "feedback_quality",
    "personalization_quality",
]


def convert_row(sheet_name: str, row: dict) -> dict:
    """Apply sheet-specific type transformations to a row."""
    if sheet_name == "personalization_quality":
        raw = row.get("ltm_memories", "")
        row["ltm_memories"] = (
            [m.strip() for m in raw.split(";") if m.strip()]
            if isinstance(raw, str)
            else []
        )
    if sheet_name == "feedback_quality":
        row["overall_quiz_score"] = float(row["overall_quiz_score"])
    return row


def main():
    if not EXCEL_PATH.exists():
        raise FileNotFoundError(f"Excel file not found at: {EXCEL_PATH}")

    dataset = {}

    for sheet in SHEETS:
        try:
            df = pd.read_excel(EXCEL_PATH, sheet_name=sheet, dtype=str)
        except Exception as e:
            raise ValueError(f"Could not read sheet '{sheet}': {e}")

        df.fillna("", inplace=True)
        rows = df.to_dict(orient="records")
        dataset[sheet] = [convert_row(sheet, row) for row in rows]
        print(f"  {sheet}: {len(rows)} pairs loaded")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\nDataset written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()