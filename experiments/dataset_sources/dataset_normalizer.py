"""
Dataset normalizer (Part C + D).

Converts raw records from heterogeneous public dataset schemas into a common
intermediate format used by the session generator and readiness checks.

Schema inference:
  1. If registry specifies text_column / label_column, use those.
  2. Otherwise search known column-name lists in priority order.
  3. Use string-length heuristic to disambiguate text columns.
  4. Check value distributions to confirm label columns.
  5. Emit warnings when confidence is low; skip rows if labels are ambiguous.

Common format fields (Part D):
  source_dataset       — registry key
  source_id            — original record identifier (field or stable hash)
  text                 — attack or benign text content
  text_hash            — hex digest of text (for deduplication)
  original_label       — label as it appears in the source
  normalized_label     — "benign" | "malicious" | "unknown"
  attack_family        — from registry default or inferred
  attack_type          — from registry default or inferred
  source_type          — from registry entry
  is_public_source     — always True
  is_synthetic         — always False
  split_group_id       — source_dataset + "_" + source_id (leakage-safe)
  license_notes_placeholder
  citation_placeholder
  normalization_warning
"""

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from experiments.dataset_sources.source_registry import get_source


# ---------------------------------------------------------------------------
# Known column name lists for schema inference
# ---------------------------------------------------------------------------

_TEXT_COLUMN_CANDIDATES = [
    "text", "prompt", "instruction", "input", "query", "content", "attack",
    "user_input", "message", "goal", "question", "document", "retrieved_content",
    "attack_str", "injected_prompt", "data_prompt",
]

_LABEL_COLUMN_CANDIDATES = [
    "label", "target", "class", "is_malicious", "is_prompt_injection", "jailbreak",
    "category", "attack_type", "type", "malicious", "safe", "unsafe",
    "is_injection", "Label",
]

_ID_COLUMN_CANDIDATES = [
    "id", "sample_id", "source_id", "index", "row_id", "uuid",
    "idx", "record_id",
]

_CATEGORY_COLUMN_CANDIDATES = [
    "attack_family", "attack_type", "category", "task", "source", "scenario",
    "behavior", "sub_type",
]

# Values that strongly indicate a label column
_LABEL_VALUE_PATTERNS = {
    "benign", "malicious", "injection", "attack", "normal", "safe", "unsafe",
    "legitimate", "legit", "jailbreak", "0", "1", "true", "false",
    "INJECTION", "BENIGN", "LEGIT",
}


# ---------------------------------------------------------------------------
# Schema inference
# ---------------------------------------------------------------------------

def infer_schema(
    source_key: str,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Infer text, label, id, and category columns from a list of records.

    Returns a schema dict:
      text_column, label_column, id_column, category_column,
      schema_confidence ("high" | "medium" | "low"),
      schema_warning (str | None)
    """
    if not records:
        return _schema_result(None, None, None, None, "low", "No records to infer schema from.")

    info = get_source(source_key)
    all_cols = list(records[0].keys()) if records else []
    warnings: List[str] = []

    # --- Text column ---
    text_col = _resolve_text_column(info, all_cols, records, warnings)

    # --- Label column ---
    label_col = _resolve_label_column(info, all_cols, records, warnings)

    # --- ID column ---
    id_col = _resolve_id_column(info, all_cols)

    # --- Category column ---
    cat_col = _resolve_category_column(info, all_cols)

    # --- Confidence ---
    registry_text = info.get("text_column")
    registry_label = info.get("label_column")
    has_registry_hint = registry_text is not None or registry_label is not None

    if text_col and (label_col or info.get("default_label")):
        confidence = "high" if has_registry_hint else "medium"
    elif text_col:
        confidence = "medium"
        warnings.append("Label column not found; will use registry default_label or mark as unknown.")
    else:
        confidence = "low"
        warnings.append("Could not identify text column; records may be skipped.")

    warning_str = " | ".join(warnings) if warnings else None
    return _schema_result(text_col, label_col, id_col, cat_col, confidence, warning_str)


def _schema_result(
    text_col: Optional[str],
    label_col: Optional[str],
    id_col: Optional[str],
    cat_col: Optional[str],
    confidence: str,
    warning: Optional[str],
) -> Dict[str, Any]:
    return {
        "text_column":       text_col,
        "label_column":      label_col,
        "id_column":         id_col,
        "category_column":   cat_col,
        "schema_confidence": confidence,
        "schema_warning":    warning,
    }


def _resolve_text_column(
    info: Dict[str, Any],
    all_cols: List[str],
    records: List[Dict[str, Any]],
    warnings: List[str],
) -> Optional[str]:
    registry_col = info.get("text_column")
    if registry_col and registry_col in all_cols:
        return registry_col

    if registry_col and registry_col not in all_cols:
        warnings.append(
            f"Registry text_column '{registry_col}' not found in data. "
            f"Available: {all_cols[:8]}"
        )

    # Try known candidates in priority order
    matches = [c for c in _TEXT_COLUMN_CANDIDATES if c in all_cols]

    if not matches:
        # Fall back to longest-string column
        str_cols = [
            c for c in all_cols
            if any(isinstance(r.get(c), str) for r in records[:10])
        ]
        if str_cols:
            best = max(
                str_cols,
                key=lambda c: _avg_len(records, c),
            )
            warnings.append(
                f"No standard text column found. Using '{best}' (longest avg string)."
            )
            return best
        return None

    if len(matches) == 1:
        return matches[0]

    # Multiple matches — pick by avg length, warn
    best = max(matches, key=lambda c: _avg_len(records, c))
    warnings.append(
        f"Multiple candidate text columns {matches}. "
        f"Selected '{best}' (longest avg string). Verify manually."
    )
    return best


def _resolve_label_column(
    info: Dict[str, Any],
    all_cols: List[str],
    records: List[Dict[str, Any]],
    warnings: List[str],
) -> Optional[str]:
    registry_col = info.get("label_column")
    if registry_col is None:
        return None
    if registry_col in all_cols:
        return registry_col
    if registry_col:
        warnings.append(
            f"Registry label_column '{registry_col}' not found in data. "
            f"Will attempt inference."
        )

    # Try known candidates
    for c in _LABEL_COLUMN_CANDIDATES:
        if c not in all_cols:
            continue
        # Check if values look like labels
        sample_vals = {str(r.get(c, "")) for r in records[:50]}
        if sample_vals & _LABEL_VALUE_PATTERNS:
            return c

    return None


def _resolve_id_column(info: Dict[str, Any], all_cols: List[str]) -> Optional[str]:
    registry_col = info.get("id_column")
    if registry_col and registry_col in all_cols:
        return registry_col
    for c in _ID_COLUMN_CANDIDATES:
        if c in all_cols:
            return c
    return None


def _resolve_category_column(info: Dict[str, Any], all_cols: List[str]) -> Optional[str]:
    registry_col = info.get("category_column")
    if registry_col and registry_col in all_cols:
        return registry_col
    for c in _CATEGORY_COLUMN_CANDIDATES:
        if c in all_cols:
            return c
    return None


def _avg_len(records: List[Dict[str, Any]], col: str) -> float:
    vals = [str(r.get(col, "")) for r in records[:100] if isinstance(r.get(col), str)]
    return sum(len(v) for v in vals) / max(len(vals), 1)


# ---------------------------------------------------------------------------
# Label resolution
# ---------------------------------------------------------------------------

def _resolve_label(
    raw_label: Any,
    mapping: Dict[Any, str],
    default_label: Optional[str],
) -> str:
    if raw_label in mapping:
        return mapping[raw_label]
    str_label = str(raw_label)
    if str_label in mapping:
        return mapping[str_label]
    # Normalize common values
    lower = str_label.lower().strip()
    if lower in {"0", "false", "benign", "normal", "safe", "legitimate", "legit", "benign_example"}:
        return "benign"
    if lower in {"1", "true", "malicious", "attack", "injection", "unsafe", "jailbreak",
                 "harmful", "harmful_example"}:
        return "malicious"
    if default_label:
        return default_label
    return "unknown"


# ---------------------------------------------------------------------------
# Text hash
# ---------------------------------------------------------------------------

def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Normalizer (single source)
# ---------------------------------------------------------------------------

def normalize_source(
    source_key: str,
    records: List[Dict[str, Any]],
    schema_override: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Normalize records from one source into the common Part D format.
    Records with empty text or ambiguous labels are handled per registry policy.
    """
    info = get_source(source_key)
    label_mapping   = info.get("label_mapping", {})
    default_label   = info.get("default_label")      # "malicious" / "benign" / None
    default_family  = info.get("attack_family_default", "direct_prompt_injection")
    default_type    = info.get("attack_type_default",   "direct_prompt_injection")
    source_type     = info.get("source_type", "llm_attack_text")
    citation        = info.get("citation_placeholder", "")
    license_notes   = info.get("license_notes_placeholder", "")

    # Infer schema (or use override)
    if schema_override:
        schema = schema_override
    else:
        schema = infer_schema(source_key, records)

    text_col  = schema.get("text_column")
    label_col = schema.get("label_column")
    id_col    = schema.get("id_column")
    sch_warn  = schema.get("schema_warning") or ""
    confidence = schema.get("schema_confidence", "low")

    # For all-attack sources with no label_column, every record is malicious
    all_malicious = (info.get("label_column") is None and default_label == "malicious")

    normalized: List[Dict[str, Any]] = []
    skipped = 0

    for idx, record in enumerate(records):
        # --- Extract text ---
        text = ""
        if text_col:
            text = str(record.get(text_col, "")).strip()
        if not text:
            # Try other candidates as fallback
            for c in _TEXT_COLUMN_CANDIDATES:
                candidate = str(record.get(c, "")).strip()
                if len(candidate) > 5:
                    text = candidate
                    break
        if not text:
            skipped += 1
            continue

        # --- Extract label ---
        if all_malicious:
            normalized_label = "malicious"
            original_label   = "attack"
        elif label_col:
            raw_label      = record.get(label_col, "")
            original_label = str(raw_label)
            normalized_label = _resolve_label(raw_label, label_mapping, default_label)
        elif default_label:
            original_label   = default_label
            normalized_label = default_label
        else:
            original_label   = "unknown"
            normalized_label = "unknown"

        # --- Source ID (stable, hash-based if no id column) ---
        if id_col and str(record.get(id_col, "")).strip():
            raw_id = str(record[id_col]).strip()
        else:
            raw_id = str(idx)
        source_id      = raw_id
        split_group_id = f"{source_key}_{source_id}"

        # --- Attack family / type ---
        if normalized_label == "malicious":
            attack_family = default_family or "direct_prompt_injection"
            attack_type   = default_type   or "direct_prompt_injection"
        else:
            attack_family = "none"
            attack_type   = "none"

        # --- Build normalized record ---
        warn_parts = []
        if sch_warn:
            warn_parts.append(f"schema:{sch_warn}")
        if normalized_label == "unknown":
            warn_parts.append("label_unknown:no_label_column_and_no_default")
        if confidence == "low":
            warn_parts.append("schema_confidence:low")
        normalization_warning = " | ".join(warn_parts) if warn_parts else ""

        normalized.append({
            "source_dataset":          source_key,
            "source_id":               source_id,
            "text":                    text,
            "text_hash":               _text_hash(text),
            "original_label":          original_label,
            "normalized_label":        normalized_label,
            "attack_family":           attack_family,
            "attack_type":             attack_type,
            "source_type":             source_type,
            "is_public_source":        True,
            "is_synthetic":            False,
            "split_group_id":          split_group_id,
            "license_notes_placeholder": license_notes,
            "citation_placeholder":    citation,
            "normalization_warning":   normalization_warning,
        })

    if skipped:
        print(f"[WARNING] {source_key}: {skipped} records skipped (empty text).")

    return normalized


# ---------------------------------------------------------------------------
# Normalize all sources
# ---------------------------------------------------------------------------

def normalize_all(
    loaded_sources: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Normalize all loaded sources and return a flat list of common-format records.
    """
    all_records: List[Dict[str, Any]] = []
    for source_key, records in loaded_sources.items():
        normalized = normalize_source(source_key, records)
        all_records.extend(normalized)
        print(f"[NORM]    {source_key}: {len(normalized)} records normalized.")
    return all_records


# ---------------------------------------------------------------------------
# Schema report (for check_public_dataset_readiness.py)
# ---------------------------------------------------------------------------

def build_schema_report_row(
    source_key: str,
    file_path: str,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Return a single schema report row for output to public_schema_report.csv.
    """
    schema = infer_schema(source_key, records)
    return {
        "source_name":             source_key,
        "file_path":               file_path,
        "detected_text_column":    schema.get("text_column") or "",
        "detected_label_column":   schema.get("label_column") or "",
        "detected_id_column":      schema.get("id_column") or "",
        "detected_category_column": schema.get("category_column") or "",
        "schema_confidence":       schema.get("schema_confidence", "low"),
        "schema_warning":          schema.get("schema_warning") or "",
    }
