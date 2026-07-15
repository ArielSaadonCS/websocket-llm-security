"""
Public LLM attack dataset loader.

Reads local files placed in data/external/ and returns lists of raw records
or structured LoadResult dicts. Never makes network requests — all files must
be placed manually first.

Supported formats: CSV (via pandas), JSONL (line-by-line JSON).

Usage:
    from experiments.dataset_sources.public_llm_attack_loader import load_all_sources
    results = load_all_sources()   # backward-compat: dict[key → list[record]]

    # Structured results with per-file warnings:
    from experiments.dataset_sources.public_llm_attack_loader import load_all_sources_detailed
    details = load_all_sources_detailed()   # dict[key → LoadResult]
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))

try:
    import pandas as pd
    _PANDAS_OK = True
except ImportError:
    _PANDAS_OK = False

from experiments.dataset_sources.source_registry import (
    get_source,
    get_supported_sources,
    get_expected_files_for_source,
)

DEFAULT_EXTERNAL_DIR = _ROOT / "data" / "external"


# ---------------------------------------------------------------------------
# LoadResult type (plain dict for simplicity / no dataclass dependency)
# ---------------------------------------------------------------------------

def _make_load_result(
    source_key: str,
    source_name: str,
    file_path: str,
    file_found: bool,
    load_success: bool,
    total_rows: int,
    records: List[Dict[str, Any]],
    warnings: List[str],
    error: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "source_key":   source_key,
        "source_name":  source_name,
        "file_path":    file_path,
        "file_found":   file_found,
        "load_success": load_success,
        "total_rows":   total_rows,
        "records":      records,
        "warnings":     warnings,
        "error":        error,
    }


# ---------------------------------------------------------------------------
# File-level loaders
# ---------------------------------------------------------------------------

def _load_csv_file(path: Path) -> Tuple[List[Dict[str, Any]], List[str], Optional[str]]:
    """
    Load a CSV file. Returns (records, warnings, error_message).
    """
    if not _PANDAS_OK:
        return [], ["pandas not installed — cannot load CSV files."], "pandas_missing"

    if path.stat().st_size == 0:
        return [], [f"{path.name}: file is empty."], "empty_file"

    try:
        df = pd.read_csv(path, low_memory=False, encoding="utf-8")
        records = df.to_dict(orient="records")
        warnings = []
        if len(records) == 0:
            warnings.append(f"{path.name}: loaded 0 rows (file may be header-only).")
        return records, warnings, None
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(path, low_memory=False, encoding="latin-1")
            records = df.to_dict(orient="records")
            return records, [f"{path.name}: UTF-8 failed, loaded with latin-1."], None
        except Exception as exc:
            return [], [], f"CSV load failed (encoding issue): {exc}"
    except Exception as exc:
        return [], [], f"CSV load failed: {exc}"


def _load_jsonl_file(path: Path) -> Tuple[List[Dict[str, Any]], List[str], Optional[str]]:
    """
    Load a JSONL file (one JSON object per line). Returns (records, warnings, error_message).
    """
    if path.stat().st_size == 0:
        return [], [f"{path.name}: file is empty."], "empty_file"

    records = []
    warnings = []
    bad_lines = 0

    try:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
                    else:
                        bad_lines += 1
                        warnings.append(
                            f"{path.name}:{line_no} — skipping non-object line "
                            f"(type={type(obj).__name__})."
                        )
                except json.JSONDecodeError as exc:
                    bad_lines += 1
                    if bad_lines <= 3:
                        warnings.append(f"{path.name}:{line_no} — malformed JSON: {exc}")
    except UnicodeDecodeError as exc:
        return [], [f"{path.name}: encoding error: {exc}"], f"encoding_error: {exc}"
    except Exception as exc:
        return [], [], f"JSONL load failed: {exc}"

    if bad_lines > 3:
        warnings.append(f"{path.name}: {bad_lines} total malformed lines skipped.")

    return records, warnings, None


def _try_load_file(path: Path) -> Tuple[List[Dict[str, Any]], List[str], Optional[str]]:
    """Dispatch to the correct file loader based on extension."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_csv_file(path)
    elif suffix in (".jsonl", ".json"):
        return _load_jsonl_file(path)
    else:
        return [], [], f"Unsupported file extension: {suffix}"


# ---------------------------------------------------------------------------
# Source-level loader (structured, multi-file aware)
# ---------------------------------------------------------------------------

def load_source_detailed(
    source_key: str,
    external_dir: Optional[Path] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Load a single source and return a structured LoadResult dict.
    Tries all expected filenames for the source; uses the first successful load.
    Returns a LoadResult even if the file is missing.
    """
    external_dir = external_dir or DEFAULT_EXTERNAL_DIR
    info = get_source(source_key)
    source_name = info.get("source_name", source_key)

    if not info.get("supported", False):
        return _make_load_result(
            source_key=source_key,
            source_name=source_name,
            file_path="",
            file_found=False,
            load_success=False,
            total_rows=0,
            records=[],
            warnings=[f"Source '{source_key}' is not supported for direct integration "
                       f"(external reference only)."],
            error="not_supported",
        )

    # Try all expected filenames, use first found
    expected_files = get_expected_files_for_source(source_key)
    if not expected_files:
        return _make_load_result(
            source_key=source_key,
            source_name=source_name,
            file_path="",
            file_found=False,
            load_success=False,
            total_rows=0,
            records=[],
            warnings=["No expected filenames defined for this source."],
            error="no_filename_defined",
        )

    found_path: Optional[Path] = None
    for fn in expected_files:
        candidate = external_dir / fn
        if candidate.exists():
            found_path = candidate
            break

    if found_path is None:
        manual_hint = " | ".join(str(external_dir / fn) for fn in expected_files[:2])
        return _make_load_result(
            source_key=source_key,
            source_name=source_name,
            file_path=str(external_dir / expected_files[0]),
            file_found=False,
            load_success=False,
            total_rows=0,
            records=[],
            warnings=[
                f"No file found for '{source_key}'. "
                f"Expected one of: {expected_files}. "
                f"Place file at e.g.: {manual_hint}"
            ],
            error="file_not_found",
        )

    # Found a file — try loading it
    records, warnings, error = _try_load_file(found_path)

    if error and error not in ("empty_file",):
        return _make_load_result(
            source_key=source_key,
            source_name=source_name,
            file_path=str(found_path),
            file_found=True,
            load_success=False,
            total_rows=0,
            records=[],
            warnings=warnings,
            error=error,
        )

    if max_samples and len(records) > max_samples:
        warnings.append(f"Truncated to {max_samples} samples (had {len(records)}).")
        records = records[:max_samples]

    return _make_load_result(
        source_key=source_key,
        source_name=source_name,
        file_path=str(found_path),
        file_found=True,
        load_success=len(records) > 0,
        total_rows=len(records),
        records=records,
        warnings=warnings,
        error=error,
    )


# ---------------------------------------------------------------------------
# Multi-source loader (structured)
# ---------------------------------------------------------------------------

def load_all_sources_detailed(
    external_dir: Optional[Path] = None,
    source_names: Optional[List[str]] = None,
    max_per_source: Optional[int] = None,
    include_unsupported: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Load all sources (or a named subset) and return structured LoadResult dicts.

    Args:
        include_unsupported: if True, also include external reference sources
                             (they will always return load_success=False).
    """
    external_dir = external_dir or DEFAULT_EXTERNAL_DIR
    external_dir.mkdir(parents=True, exist_ok=True)

    from experiments.dataset_sources.source_registry import get_all_sources
    all_src = get_all_sources()

    if source_names:
        keys_to_load = source_names
    elif include_unsupported:
        keys_to_load = list(all_src.keys())
    else:
        keys_to_load = list(get_supported_sources().keys())

    results: Dict[str, Dict[str, Any]] = {}
    for key in keys_to_load:
        try:
            result = load_source_detailed(key, external_dir, max_per_source)
        except KeyError as exc:
            result = _make_load_result(
                source_key=key,
                source_name=key,
                file_path="",
                file_found=False,
                load_success=False,
                total_rows=0,
                records=[],
                warnings=[f"Unknown source key: {exc}"],
                error="unknown_key",
            )
        results[key] = result

    found_count = sum(1 for r in results.values() if r["file_found"])
    success_count = sum(1 for r in results.values() if r["load_success"])
    total_records = sum(r["total_rows"] for r in results.values())

    if found_count == 0:
        print("[INFO]    No public source files found in data/external/.")
        print("          Proceeding with synthetic data only.")
    else:
        print(
            f"[INFO]    Public sources: {found_count} file(s) found, "
            f"{success_count} loaded successfully, {total_records} total records."
        )

    return results


# ---------------------------------------------------------------------------
# Backward-compatible API (returns raw records, not LoadResult)
# ---------------------------------------------------------------------------

def load_source(
    source_key: str,
    external_dir: Optional[Path] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Load raw records from a single named source.
    Returns an empty list if the file does not exist.
    Prints status messages. Backward-compatible with original API.
    """
    external_dir = external_dir or DEFAULT_EXTERNAL_DIR
    info = get_source(source_key)

    if not info.get("supported", False):
        print(
            f"[SKIP]    {source_key}: not supported for direct integration "
            f"(external reference only)."
        )
        return []

    result = load_source_detailed(source_key, external_dir, max_samples)

    if not result["file_found"]:
        print(f"[SKIP]    {info['source_name']}: {result['warnings'][0] if result['warnings'] else 'file not found'}")
        return []

    for w in result["warnings"]:
        print(f"[WARNING] {w}")

    if result["load_success"]:
        print(f"[OK]      {info['source_name']}: {result['total_rows']} records loaded.")
    else:
        print(f"[ERROR]   {info['source_name']}: load failed — {result['error']}")

    return result["records"]


def load_all_sources(
    external_dir: Optional[Path] = None,
    source_names: Optional[List[str]] = None,
    max_per_source: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load all supported sources. Returns dict mapping source_key → list of raw records.
    Sources with missing files are skipped after a warning.
    Backward-compatible with original API.
    """
    external_dir = external_dir or DEFAULT_EXTERNAL_DIR
    external_dir.mkdir(parents=True, exist_ok=True)

    sources_to_load = source_names if source_names else list(get_supported_sources().keys())
    result: Dict[str, List[Dict[str, Any]]] = {}

    for key in sources_to_load:
        try:
            records = load_source(key, external_dir, max_samples=max_per_source)
            if records:
                result[key] = records
        except KeyError as exc:
            print(f"[WARNING] {exc}")

    if not result:
        print("[INFO]    No public source files found in data/external/.")
        print("          Proceeding with synthetic data only.")
    else:
        total = sum(len(v) for v in result.values())
        print(
            f"[INFO]    Public sources loaded: {len(result)} source(s), "
            f"{total} total records."
        )

    return result
