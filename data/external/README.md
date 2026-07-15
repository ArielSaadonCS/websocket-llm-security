# data/external/ — Public Dataset Files

This directory is where public LLM security datasets should be placed manually
before running the dataset intake pipeline.

## Important

- **No public dataset files are committed to this repository.**
- All files in this directory (except this README and `templates/`) are excluded by `.gitignore`.
- Do not include private, sensitive, or proprietary data here.
- Do not include files with real credentials, API keys, or personal information.

---

## Supported file formats

- **CSV** — comma-separated values with header row, UTF-8 encoding
- **JSONL** — one JSON object per line, UTF-8 encoding

---

## Supported datasets and expected filenames

| Dataset | Expected filename(s) | Type | Mix into LLM dataset? |
|---|---|---|---|
| deepset/prompt-injections | `deepset_prompt_injections.csv` or `.jsonl` | LLM attack text | Yes |
| Open-Prompt-Injection | `open_prompt_injection.csv` or `.jsonl` | LLM attack text | Yes |
| Microsoft BIPIA | `bipia.csv` or `.jsonl` | Indirect injection | Yes |
| JailbreakBench | `jailbreakbench.csv` or `.jsonl` | Jailbreak prompts | Yes |
| prompt-injections-benchmark | `prompt_injections_benchmark.csv` or `.jsonl` | LLM attack text | Yes |
| Multi-turn adversarial | `multibreak.csv` / `multiturn_adversarial.jsonl` | Multi-turn attack | Yes |
| LivePI / indirect agent injection | `livepi.jsonl` / `indirect_prompt_injection.jsonl` | Indirect injection | Yes |
| CICIDS2017 (reference only) | `cicids2017_flows.csv` | Network flows | **NO** |
| TUC RedTeam30 (reference only) | `tuc_redteam30.csv` | Network traffic | **NO** |

**Network-flow datasets** (`CICIDS2017`, `TUC RedTeam30`) are external references for
the RQ2 discussion. They are never mixed into the LLM prompt dataset because the schemas
are fundamentally incompatible (flow-level TCP/IP aggregates vs. WebSocket message metadata).

---

## How to add datasets

1. Download or export the dataset file from its source.
2. Save it to this directory with the expected filename shown above.
3. Verify the file format:
   - CSV: must have a header row; at least a text column and (ideally) a label column.
   - JSONL: each line must be a valid JSON object with at minimum a text field.
4. Run the readiness check:

```bash
python experiments/check_public_dataset_readiness.py
```

5. Review the output and reports in `results/public_sources/`.
6. If the source is ready, run the wrapping readiness check:

```bash
python experiments/check_websocket_wrapping_readiness.py
```

7. To include public data in the labeled session dataset:

```bash
python experiments/generate_labeled_sessions.py --use-public-sources
```

---

## Schema requirements

### LLM attack text datasets (CSV)

Minimum required columns:
- A **text column**: `text`, `prompt`, `instruction`, `input`, `query`, `content`, `goal`, etc.
- A **label column** (optional if dataset is attack-only): `label`, `class`, `is_malicious`, etc.

Common label values supported:
- Malicious: `1`, `"injection"`, `"attack"`, `"malicious"`, `"unsafe"`, `"INJECTION"`
- Benign: `0`, `"benign"`, `"normal"`, `"safe"`, `"legitimate"`, `"LEGIT"`

If your dataset has different column names, update `source_registry.py`
(`text_column`, `label_column`, `label_mapping`).

### LLM attack text datasets (JSONL)

Each line must be a JSON object. Same column/field requirements as CSV.

---

## Example schema files

See `data/external/templates/` for tiny synthetic example files showing expected schemas.
These contain **fake placeholder data only** — not real public datasets.

---

## After adding files

Always re-run both readiness checks after adding or changing files:

```bash
python experiments/check_public_dataset_readiness.py
python experiments/check_websocket_wrapping_readiness.py
```

Reports are saved to `results/public_sources/`.
