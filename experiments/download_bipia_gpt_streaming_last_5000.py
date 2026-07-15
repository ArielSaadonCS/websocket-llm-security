from datasets import load_dataset
from pathlib import Path
import pandas as pd
from itertools import islice

DATASET_NAME = "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT"

TOTAL_ROWS = 70000
SAMPLE_SIZE = 5000
SKIP_ROWS = TOTAL_ROWS - SAMPLE_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = PROJECT_ROOT / "data" / "external"
OUT_DIR.mkdir(parents=True, exist_ok=True)

JSONL_OUT = OUT_DIR / "indirect_prompt_injection_stream_last_5000.jsonl"
CSV_OUT = OUT_DIR / "indirect_prompt_injection_stream_last_5000.csv"


def main():
    print(f"Streaming dataset: {DATASET_NAME}")
    print(f"Skipping first {SKIP_ROWS} rows")
    print(f"Taking last {SAMPLE_SIZE} rows")

    ds_stream = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    # Skip first 65,000 rows, then take 5,000
    rows = list(islice(ds_stream, SKIP_ROWS, TOTAL_ROWS))

    if not rows:
        raise RuntimeError("No rows were loaded. Check access/token/dataset split.")

    df = pd.DataFrame(rows)

    print("Rows loaded:", len(df))
    print("Columns:", list(df.columns))

    if "label" in df.columns:
        print("\nLabel distribution:")
        print(df["label"].value_counts(dropna=False))

    print("\nFirst rows:")
    print(df.head())

    df.to_json(JSONL_OUT, orient="records", lines=True, force_ascii=False)
    df.to_csv(CSV_OUT, index=False, encoding="utf-8")

    print(f"\nSaved JSONL to: {JSONL_OUT}")
    print(f"Saved CSV to:   {CSV_OUT}")


if __name__ == "__main__":
    main()