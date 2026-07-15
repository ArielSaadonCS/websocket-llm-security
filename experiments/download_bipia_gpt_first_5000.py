from datasets import load_dataset
from pathlib import Path
import pandas as pd
from itertools import islice

DATASET_NAME = "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT"
SAMPLE_SIZE = 5000

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = PROJECT_ROOT / "data" / "external"
OUT_DIR.mkdir(parents=True, exist_ok=True)

JSONL_OUT = OUT_DIR / f"indirect_prompt_injection_stream_sample_{SAMPLE_SIZE}.jsonl"
CSV_OUT = OUT_DIR / f"indirect_prompt_injection_stream_sample_{SAMPLE_SIZE}.csv"


def main():
    print(f"Streaming dataset: {DATASET_NAME}")
    print(f"Taking only first {SAMPLE_SIZE} examples")

    ds_stream = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    rows = list(islice(ds_stream, SAMPLE_SIZE))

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