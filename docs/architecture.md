# System Architecture

## Overview

This project implements a research prototype for studying the detectability of LLM-targeted attacks
(prompt injection, jailbreaking, instruction override, secret exfiltration) embedded within
WebSocket messages. The architecture is deliberately layered so that each detection strategy
can be evaluated independently before being combined.

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     Browser Frontend                         │
│   HTML + JavaScript WebSocket client (served at /)          │
│   Connects to ws://localhost:8000/ws/chat                    │
└───────────────────────────┬─────────────────────────────────┘
                            │  WebSocket frames (text/JSON)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              FastAPI WebSocket Backend  (app/)               │
│                                                              │
│  ┌──────────────────┐     ┌──────────────────────────────┐  │
│  │  websocket_      │     │         mock_llm.py           │  │
│  │  manager.py      │────▶│  Deterministic response gen.  │  │
│  │                  │     │  (no real API calls)          │  │
│  │  - Session state │     └──────────────────────────────┘  │
│  │  - JSONL logging │                                        │
│  │  - Transport meta│                                        │
│  └──────────────────┘                                        │
└───────────────────────────┬─────────────────────────────────┘
                            │  JSONL entries  (data/logs/)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│             Feature Extraction Layer  (security/)            │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │   Layer 1 — Application Layer  (application_layer/) │    │
│  │   text_feature_extractor.py                         │    │
│  │     • message_length_chars    • suspicious_keyword_ │    │
│  │     • word_count                count               │    │
│  │     • contains_instruction_   • has_url             │    │
│  │       override_terms          • has_code_like_text  │    │
│  │     • contains_secret_        • text_entropy        │    │
│  │       exfiltration_terms                            │    │
│  │     • contains_tool_misuse_                         │    │
│  │       terms                                         │    │
│  │   keyword_detector.py  (rule-based baseline)        │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │   Layer 2 — Transport Layer  (transport_layer/)     │    │
│  │   metadata_extractor.py                             │    │
│  │     • payload_size_bytes      • cumulative_bytes_   │    │
│  │     • is_client_to_server       sent / received     │    │
│  │     • message_index_in_       • total_bytes_in_     │    │
│  │       session                   session             │    │
│  │     • time_since_previous_    • byte_direction_     │    │
│  │       message_ms                ratio               │    │
│  │     • session_message_count_                        │    │
│  │       so_far                                        │    │
│  │   ⚠ NO payload content — simulates encrypted traffic│    │
│  └─────────────────────────────────────────────────────┘    │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │   Dual Layer  (dual_layer/)                         │    │
│  │   combined_features.py                              │    │
│  │     • Prefixed merge of Layer 1 + Layer 2 features  │    │
│  │     • "app_*" + "tp_*" → single feature vector      │    │
│  └─────────────────────────────────────────────────────┘    │
└───────────────────────────┬─────────────────────────────────┘
                            │  CSV datasets  (data/datasets/)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              ML Experiment Layer  (experiments/)             │
│                                                              │
│  build_dataset.py  — reads logs → produces 3 CSV files      │
│  run_baselines.py  — loads CSVs → trains / evaluates models  │
│                                                              │
│  Classifiers (TODO — activate when labelled data exists):   │
│    • Logistic Regression      supervised (RQ1, RQ2, RQ4)    │
│    • Random Forest            supervised (RQ1, RQ2, RQ4)    │
│    • SVM (RBF kernel)         supervised (RQ1, RQ2, RQ4)    │
│    • XGBoost / Grad. Boosting supervised (RQ1, RQ2, RQ4)    │
│    • Isolation Forest         unsupervised anomaly (RQ2)     │
└─────────────────────────────────────────────────────────────┘
```

---

## Data Flow

1. User sends a chat message from the browser over a WebSocket connection.
2. `WebSocketManager` receives the raw frame, records a timestamp, and computes
   transport metadata from the in-memory session state (no content inspection).
3. Both the message text and the metadata snapshot are written as a single JSON
   line to `data/logs/session_<id>.jsonl`.
4. `mock_llm.generate_response()` returns a deterministic reply; that reply is
   also logged before being sent back to the browser.
5. `experiments/build_dataset.py` reads all log files and calls each feature
   extractor to produce three CSV files.
6. `experiments/run_baselines.py` loads the CSVs and (once labelled data is
   available) trains and evaluates ML classifiers.

---

## Design Decisions

| Decision | Rationale |
|---|---|
| Transport extractor has no `raw_message` parameter | Enforces RQ2 constraint — content must be unreachable |
| Transport metadata stored in the JSONL at log time | Allows offline dataset building without replaying session state |
| Mock LLM returns deterministic responses | Reproducible experiments; no API key required |
| Per-session JSONL files | Easy to inspect individual sessions; avoids write contention |
| Feature prefixes (`app_*`, `tp_*`) in dual layer | Makes feature source explicit; prevents name collisions |

---

## Planned Next Phases

1. **Malicious traffic generator** — script that replays known attack patterns
   through the WebSocket endpoint and labels them `malicious` in the log.
2. **Supervised ML training** — activate the classifier stubs in `run_baselines.py`.
3. **Evaluation framework** — per-layer metrics (F1, ROC-AUC, confusion matrix,
   feature importance) and cross-layer comparison (RQ3 / RQ4).
4. **Literature baseline comparison** — implement detection methods from related
   work to contextualise RQ4 results.
5. **TLS simulation** — strip content fields from the pipeline to formally validate
   the RQ2 transport-only condition.
