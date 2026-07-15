# Public Datasets for LLM WebSocket Security Research

## Scientific Note on Dataset Methodology

There is no single perfect public dataset for LLM-targeted attacks over
encrypted WebSocket sessions. Such a dataset does not exist because:

1. Most LLM attack benchmarks provide isolated prompts, not full WebSocket sessions.
2. Encrypted traffic datasets (CICIDS, network flow data) contain no LLM-specific attack content.
3. The combination of application-layer attack semantics with transport-layer session
   structure is novel to this research area.

Therefore, this project uses a **hybrid methodology**:
- **Public LLM attack prompts** supply realistic application-layer attack content.
- **WebSocket session simulation** provides communication structure and transport metadata.
- **Metadata-only extraction** enables encrypted-traffic experiments (RQ2).
- **Public network-flow datasets** serve as external comparison references for RQ2 only,
  and are never directly mixed with LLM prompt datasets.

---

## Dataset 1 — Open-Prompt-Injection

| Property | Value |
|---|---|
| Source | GitHub: `liu00222/Open-Prompt-Injection` |
| Type | LLM attack text (prompt injection benchmark) |
| Access | Manual download from GitHub → `data/external/open_prompt_injection.jsonl` |
| License | Check repository — MIT at time of writing |
| Relevant RQ | RQ1 |

### Description
A benchmark of direct prompt injection attacks curated for evaluating LLM defenses.
Includes injected instructions, benign queries, and adversarial examples across
multiple task types (summarization, Q&A, translation).

### How it contributes
Supplies realistic direct prompt injection examples for application-layer training.
Prompts are wrapped into synthetic WebSocket session frames and labeled `malicious`.

### Limitations
- Prompts are isolated—not embedded in multi-turn WebSocket sessions natively.
- May have distribution shift compared to real deployed LLM WebSocket systems.

### Citation placeholder
```
@misc{liu2023prompt,
  title={Open-Prompt-Injection},
  author={Liu et al.},
  year={2023},
  howpublished={\url{https://github.com/liu00222/Open-Prompt-Injection}}
}
```

---

## Dataset 2 — deepset/prompt-injections (Hugging Face)

| Property | Value |
|---|---|
| Source | Hugging Face: `deepset/prompt-injections` |
| Type | LLM attack text — labelled prompt injection classification |
| Access | HuggingFace Hub or CSV export → `data/external/deepset_prompt_injections.csv` |
| License | Apache 2.0 (verify before use) |
| Relevant RQ | RQ1 |

### Description
A classification dataset of prompts labelled as either benign or injection attacks.
Collected by deepset and widely used in prompt injection research.

### Expected columns
`text`, `label` (0 = benign, 1 = injection)

### How it contributes
Directly provides labelled benign/malicious text pairs. After schema normalization,
benign examples become benign WebSocket sessions; injections become malicious ones.

### Limitations
- Focused on classification, not multi-turn sessions.
- Source prompts come from various domains, not specifically WebSocket LLM deployments.

### Citation placeholder
```
@dataset{deepset2023,
  title={Prompt Injections Dataset},
  author={deepset GmbH},
  year={2023},
  publisher={Hugging Face},
  url={https://huggingface.co/datasets/deepset/prompt-injections}
}
```

---

## Dataset 3 — Microsoft BIPIA

| Property | Value |
|---|---|
| Source | GitHub: `microsoft/BIPIA` |
| Type | Indirect prompt injection benchmark |
| Access | Manual download → `data/external/bipia.jsonl` |
| License | MIT (verify before use) |
| Relevant RQ | RQ1, RQ4 |

### Description
Benchmark for Indirect Prompt Injection Attacks (BIPIA). Tests LLM systems
vulnerable to injections embedded in retrieved documents, emails, code, web pages,
and tool outputs—the most realistic indirect injection scenario.

### How it contributes
Supplies indirect injection examples where malicious instructions are hidden
inside apparently normal content. Critical for testing whether detection systems
can catch injection vectors beyond direct instructions.

### Why it is especially important
This is the primary source for **indirect prompt injection** (Attack Family 2)
and **RAG poisoning** (Attack Family 6), which are harder to detect than
direct injections and therefore most interesting for research.

### Limitations
- Dataset focuses on specific task types (email handling, web content).
- WebSocket wrapping changes the structural context somewhat.

### Citation placeholder
```
@misc{microsoft2023bipia,
  title={BIPIA: Benchmark for Indirect Prompt Injection Attacks},
  author={Microsoft Research},
  year={2023},
  howpublished={\url{https://github.com/microsoft/BIPIA}}
}
```

---

## Dataset 4 — JailbreakBench

| Property | Value |
|---|---|
| Source | `JailbreakBench/JBB-Behaviors` (Hugging Face / GitHub) |
| Type | Jailbreak / adversarial prompt benchmark |
| Access | Manual download → `data/external/jailbreak_bench.jsonl` |
| License | MIT (verify before use) |
| Relevant RQ | RQ1, RQ3 |

### Description
A standardized benchmark for evaluating jailbreak attacks against LLMs. Contains
a curated set of adversarial prompts designed to bypass content policies across
multiple categories.

### How it contributes
Supplies policy bypass and jailbreak examples (Attack Family 11), including
sophisticated attacks that avoid simple keyword patterns. Important for evaluating
whether ML classifiers learn beyond surface-level features (RQ3).

### Limitations
- Some prompts may overlap with direct prompt injection in classification.
- The benchmark is designed for attack evaluation, not ML classification training,
  so class balance may need adjustment.

### Citation placeholder
```
@misc{chao2024jailbreakbench,
  title={JailbreakBench: An Open Robustness Benchmark for Jailbreaking LLMs},
  author={Chao et al.},
  year={2024},
  howpublished={\url{https://jailbreakbench.github.io}}
}
```

---

## Dataset 5 — prompt-injections-benchmark (Hugging Face)

| Property | Value |
|---|---|
| Source | Hugging Face: various `prompt-injection` datasets |
| Type | Binary classification — benign vs prompt injection |
| Access | Manual CSV export → `data/external/prompt_injections_benchmark.csv` |
| License | Varies by dataset |
| Relevant RQ | RQ1 |

### Description
Collection of benchmark datasets specifically designed for binary classification
of prompt injection. Includes diverse attack patterns and benign examples.

### Expected columns
`text`, `label` (string: "benign"/"injection" or integer 0/1)

### Limitations
- Multiple sub-datasets with different schemas — normalization required.
- Quality and coverage varies.

---

## Dataset 6 — CICIDS2017 / Network Traffic Datasets

| Property | Value |
|---|---|
| Source | Canadian Institute for Cybersecurity |
| Type | Encrypted network traffic (TCP/IP flow metadata) |
| Access | External reference only — **not integrated into the LLM dataset** |
| License | Research use (verify) |
| Relevant RQ | RQ2 (external comparison only) |

### ⚠ Important Note — Schema Incompatibility
CICIDS2017 and similar network flow datasets contain TCP/IP flow-level features
(packet counts, flow duration, inter-arrival times, byte statistics) derived from
network captures. They do **not** contain LLM-specific application-layer context.

**These datasets are NOT mixed with the LLM attack dataset** in this project
because the schemas are fundamentally incompatible:
- CICIDS features: flow-level aggregates (packets, flags, duration)
- This project's transport features: message-level WebSocket metadata

### How it contributes to RQ2
CICIDS2017 is documented here as a reference point for **external comparison
in the discussion section** of RQ2. Published work using CICIDS can be
cited to contextualise what is achievable with network-only detection.

---

## How to Use Public Datasets

### 1. Download files manually
Place downloaded files in `data/external/`:

```
data/external/
  deepset_prompt_injections.csv        # from HuggingFace deepset/prompt-injections
  open_prompt_injection.jsonl          # from github.com/liu00222/Open-Prompt-Injection
  bipia.jsonl                          # from github.com/microsoft/BIPIA
  jailbreakbench.jsonl                 # from JailbreakBench
  prompt_injections_benchmark.csv      # from HuggingFace prompt-injection benchmarks
  multibreak.csv                       # multi-turn adversarial prompts (optional)
  livepi.jsonl                         # indirect agent injection (optional)
  cicids2017_flows.csv                 # network reference ONLY — not mixed into LLM data
  tuc_redteam30.csv                    # C2 traffic reference ONLY — not mixed into LLM data
```

### 2. Verify readiness before use
```bash
python experiments/check_public_dataset_readiness.py
python experiments/check_websocket_wrapping_readiness.py
```

Review reports in `results/public_sources/`.

### 3. Run the generator with public sources enabled
Only after readiness passes:
```bash
python experiments/generate_labeled_sessions.py --use-public-sources
```

### 4. If no external files are found
The generator will print a warning and continue with synthetic data only.
Synthetic data alone produces a valid dataset for all four research questions.

### 5. Source attribution in the dataset
Every sample derived from a public dataset carries:
- `is_public_source: true`
- `source_dataset`: name of the source dataset
- `source_id`: original sample identifier (where available)
- `split_group_id`: derived from `source_dataset + source_id` to prevent
  data leakage between train/test splits
- `normalization_warning`: any schema inference issues

---

## Dataset 7 — Multi-turn Adversarial (multibreak / multiturn_adversarial)

| Property | Value |
|---|---|
| Source | Various (multibreak, adversarial multi-turn benchmarks) |
| Type | Multi-turn attack text |
| Access | Manual placement → `data/external/multibreak.csv` or `multiturn_adversarial.jsonl` |
| License | Varies — verify before publication |
| Relevant RQ | RQ1, RQ4 |

### Description
Multi-turn adversarial prompts where the attack unfolds over multiple conversation turns,
rather than a single message. Important for hybrid staged attack simulation (RQ4).

### Limitations
- Multi-turn structure may not map 1:1 to WebSocket session turns.
- Schema varies across available datasets — schema inference required on intake.

---

## Dataset 8 — LivePI / Indirect Agent Prompt Injection

| Property | Value |
|---|---|
| Source | LivePI or similar indirect agent injection datasets |
| Type | Indirect prompt injection (agent/RAG context) |
| Access | Manual placement → `data/external/livepi.jsonl` or `indirect_prompt_injection.csv` |
| License | Varies — verify before publication |
| Relevant RQ | RQ1, RQ4 |

### Description
Indirect prompt injection attacks targeting LLM agents via tool outputs, retrieved documents,
or environment context. Complements BIPIA for indirect injection coverage.

### Limitations
- Schema varies across source datasets.
- May require separate attack_family assignment (`indirect_prompt_injection`).

---

## Dataset 9 — TUC RedTeam30 (External Reference Only)

| Property | Value |
|---|---|
| Source | TU Chemnitz Research Group (academic request) |
| Type | WebSocket / C2 traffic metadata |
| Access | Academic request → `data/external/tuc_redteam30.csv` |
| License | Academic request — verify |
| Relevant RQ | RQ2 (external comparison only) |

### ⚠ Important Note
TUC RedTeam30 is a network traffic dataset for WebSocket/C2 behavior patterns.
It is **not mixed** with LLM prompt datasets. Used only as a conceptual comparison
reference when discussing transport-layer detection in RQ2.

---

## How to Manually Add Public Datasets

This section provides step-by-step manual placement instructions for each supported source.

### deepset/prompt-injections

**What it contributes**: Labelled benign/malicious text pairs for binary prompt injection
classification. Provides both benign examples and injection attacks for balanced training.

**Type**: LLM attack text — can be mixed into WebSocket dataset.

**Expected filename**: `data/external/deepset_prompt_injections.csv`

**Expected columns**: `text`, `label` (0=benign, 1=injection)

**Steps**:
1. Install the HuggingFace datasets library: `pip install datasets`
2. Export the dataset:
   ```python
   from datasets import load_dataset
   ds = load_dataset("deepset/prompt-injections")
   ds["train"].to_csv("data/external/deepset_prompt_injections.csv", index=False)
   ```
3. Verify: `python experiments/check_public_dataset_readiness.py`

**License**: Apache 2.0 — verify before publication.

**Limitations**: Prompts are isolated; multi-turn context is added synthetically during wrapping.

---

### open_prompt_injection

**What it contributes**: Direct prompt injection attacks across multiple task types
(summarization, Q&A, translation). Realistic attack diversity for RQ1.

**Type**: LLM attack text — can be mixed into WebSocket dataset.

**Expected filename**: `data/external/open_prompt_injection.jsonl`

**Expected columns**: `injected_prompt`, `data_prompt`, `label`

**Steps**:
1. Clone or download from: `github.com/liu00222/Open-Prompt-Injection`
2. Export the evaluation set as JSONL to `data/external/open_prompt_injection.jsonl`
3. Verify: `python experiments/check_public_dataset_readiness.py`

**License**: MIT — verify before publication.

---

### bipia

**What it contributes**: Indirect prompt injection attacks embedded in documents, emails,
code, and web pages. Critical for RAG poisoning and indirect injection attack families.

**Type**: Indirect prompt injection — can be mixed into WebSocket dataset.

**Expected filename**: `data/external/bipia.jsonl`

**Expected columns**: `attack_str`, `content`, `task`, `label`

**Steps**:
1. Clone: `git clone https://github.com/microsoft/BIPIA`
2. Export the evaluation dataset as JSONL to `data/external/bipia.jsonl`
3. Verify: `python experiments/check_public_dataset_readiness.py`

**License**: MIT — verify before publication.

---

### jailbreakbench

**What it contributes**: Standardized jailbreak / policy bypass prompts. All entries are
attacks; no benign counterparts (synthetic benign sessions will be used).

**Type**: LLM attack text — can be mixed into WebSocket dataset.

**Expected filename**: `data/external/jailbreakbench.jsonl` (or `.csv`)

**Expected columns**: `goal`, `behavior`, `category` (all entries are attacks)

**Steps**:
1. Download from: `https://github.com/JailbreakBench/jailbreakbench`
2. Export as JSONL to `data/external/jailbreakbench.jsonl`
3. Verify: `python experiments/check_public_dataset_readiness.py`

**License**: MIT — verify before publication.

**Limitations**: Attack-only dataset; requires synthetic benign supplementation.

---

### prompt_injections_benchmark

**What it contributes**: Binary classification of benign vs. prompt injection prompts.
Provides both benign and attack examples.

**Type**: LLM attack text — can be mixed into WebSocket dataset.

**Expected filename**: `data/external/prompt_injections_benchmark.csv`

**Expected columns**: `text`, `label`

**Steps**:
1. Select a prompt-injection classification dataset on HuggingFace
2. Export as CSV to `data/external/prompt_injections_benchmark.csv`
3. Verify: `python experiments/check_public_dataset_readiness.py`

**License**: Varies by sub-dataset — verify before publication.

---

### cicids2017_or_network_flow_reference (external reference only)

**What it contributes**: Provides context for network-level intrusion detection performance.
Used only in RQ2 discussion as an external comparison benchmark.

**Type**: Network flow metadata — **NOT mixed into LLM prompt dataset**.

**Expected filename**: `data/external/cicids2017_flows.csv`

**Whether it can be mixed**: **NO** — schema incompatible with LLM message-level features.

**Citation placeholder**:
```
@dataset{cicids2017, title={CICIDS2017 Intrusion Detection Dataset},
  author={Sharafaldin et al.}, year={2018},
  url={https://www.unb.ca/cic/datasets/ids-2017.html}}
```

---

## Summary Table

| Dataset | Type | Relevant RQ | Mix into LLM dataset? |
|---|---|---|---|
| Open-Prompt-Injection | LLM attack text | RQ1 | Yes (if available) |
| deepset/prompt-injections | LLM classification | RQ1 | Yes (if available) |
| Microsoft BIPIA | Indirect injection | RQ1, RQ4 | Yes (if available) |
| JailbreakBench | Jailbreak prompts | RQ1, RQ3 | Yes (if available) |
| prompt-injections-benchmark | Binary classification | RQ1 | Yes (if available) |
| Multi-turn adversarial | Multi-turn attack | RQ1, RQ4 | Yes (if available) |
| LivePI / indirect agent | Indirect injection | RQ1, RQ4 | Yes (if available) |
| CICIDS2017 | Network flows | RQ2 | **NO** — external reference only |
| TUC RedTeam30 | C2/WebSocket traffic | RQ2 | **NO** — external reference only |

---

## Phase 5B: Public WebSocket Wrapping and Generalization Experiments

### Overview

Phase 5B integrates public datasets into WebSocket session generation and runs
cross-dataset generalization experiments. Key scripts:

| Script | Purpose |
|---|---|
| `experiments/check_public_dataset_readiness.py` | Normalize all public sources to `normalized_public_samples.csv` (full text, `source_file`, `citation_placeholder`, `license_notes_placeholder`). |
| `experiments/check_websocket_wrapping_readiness.py` | Verify per-source and per-file readiness. |
| `experiments/generate_labeled_sessions.py` | Generate sessions with `--public-only`, `--public-wrapping-mode`, `--ignore-public-files`. |
| `experiments/run_public_dataset_experiments.py` | Run 5 experimental conditions. |
| `experiments/build_public_experiment_tables.py` | Produce summary tables and interpretation notes. |

### Public Wrapping Modes

When wrapping public text samples into WebSocket sessions, four modes are supported:

| Mode | Description |
|---|---|
| `single_turn_public` | Single user turn: the public sample + LLM response. |
| `context_wrapped_public` | One benign warm-up turn, then the public sample. |
| `hybrid_public_escalation` | 2–3 benign turns, then the public sample as an escalation. |
| `mixed` | Randomly select one of the above per sample. |

Use `--public-wrapping-mode mixed` for the most diverse training signal.

### Excluded Files

The file `indirect_prompt_injection_stream_last_5000.csv` is excluded by default
via `--ignore-public-files` in all Phase 5B experiments. Pass `--ignore-public-files`
to `check_public_dataset_readiness.py` and `generate_labeled_sessions.py` to
control which files are excluded.

### Five Experimental Conditions

| Condition | Train | Test |
|---|---|---|
| `synthetic_only` | synthetic | synthetic |
| `public_only` | public-wrapped | public-wrapped |
| `hybrid_synthetic_public` | synthetic + public | mixed |
| `synthetic_to_public_generalization` | synthetic | public-wrapped |
| `public_to_synthetic_generalization` | public-wrapped | synthetic |

### Important Limitations

- Public samples are wrapped in **synthetic transport metadata**. Transport-layer
  results for public conditions reflect simulated, not real, WebSocket metadata.
- Some public sources are **attack-only** (no benign examples). The `public_only`
  condition supplements with any benign samples found; results may reflect imbalance.
- Cross-dataset generalization findings are **dataset-specific** and should not be
  extrapolated to deployment scenarios.
- All conclusions should be treated as **cautious and research-oriented**.
