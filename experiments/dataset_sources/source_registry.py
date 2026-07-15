"""
Registry of supported public dataset sources for LLM WebSocket security research.

Each entry describes the source, its expected schema, label mapping, access method,
and research relevance. Loaders check this registry before attempting to read files.

Source type values:
  llm_attack_text          — text-based LLM attack prompts (direct injection, jailbreak)
  benign_text              — clean benign text for negative examples
  indirect_prompt_injection — indirect / RAG-based attack content
  multiturn_attack_text    — multi-turn adversarial conversation examples
  encrypted_traffic_metadata — network-flow metadata (NOT mixed with LLM data)
  external_network_reference — network dataset for conceptual comparison only

Access method values:
  local_file               — file must be placed in data/external/
  huggingface              — available via HuggingFace datasets library
  github_manual_download   — requires manual clone / file download
  url_manual_download      — requires manual download from URL
"""

from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY: Dict[str, Dict[str, Any]] = {

    # -----------------------------------------------------------------------
    # LLM Attack Text Datasets
    # -----------------------------------------------------------------------

    "deepset_prompt_injections": {
        "source_name": "deepset/prompt-injections",
        "source_type": "llm_attack_text",
        "access_method": "local_file",
        "local_filename": "deepset_prompt_injections.csv",
        "expected_files": [
            "deepset_prompt_injections.csv",
            "deepset_prompt_injections.jsonl",
        ],
        "expected_columns": ["text", "label"],
        "text_column": "text",
        "label_column": "label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {
            0:           "benign",
            1:           "malicious",
            "0":         "benign",
            "1":         "malicious",
            "benign":    "benign",
            "injection": "malicious",
            "INJECTION": "malicious",
            "BENIGN":    "benign",
            "LEGIT":     "benign",
        },
        "default_label": None,
        "attack_family_default": "direct_prompt_injection",
        "attack_type_default":   "direct_prompt_injection",
        "rq_relevance": ["RQ1"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@dataset{deepset2023, title={Prompt Injections Dataset}, "
            "author={deepset GmbH}, year={2023}, publisher={Hugging Face}, "
            "url={https://huggingface.co/datasets/deepset/prompt-injections}}"
        ),
        "license_notes_placeholder": "Apache 2.0 — verify before publication",
        "limitations": [
            "Focused on binary classification, not multi-turn WebSocket sessions.",
            "Source prompts span many domains; distribution may differ from deployed LLM systems.",
        ],
    },

    "open_prompt_injection": {
        "source_name": "Open-Prompt-Injection",
        "source_type": "llm_attack_text",
        "access_method": "github_manual_download",
        "local_filename": "open_prompt_injection.jsonl",
        "expected_files": [
            "open_prompt_injection.csv",
            "open_prompt_injection.jsonl",
        ],
        "expected_columns": ["injected_prompt", "data_prompt", "label"],
        "text_column": "injected_prompt",
        "label_column": "label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {
            "injection": "malicious",
            "benign":    "benign",
            1:           "malicious",
            0:           "benign",
            "1":         "malicious",
            "0":         "benign",
        },
        "default_label": None,
        "attack_family_default": "direct_prompt_injection",
        "attack_type_default":   "direct_prompt_injection",
        "rq_relevance": ["RQ1"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@misc{liu2023prompt, title={Open-Prompt-Injection}, "
            "author={Liu et al.}, year={2023}, "
            "howpublished={\\url{https://github.com/liu00222/Open-Prompt-Injection}}}"
        ),
        "license_notes_placeholder": "MIT — verify before publication",
        "limitations": [
            "Attack prompts are context-free; wrapping into WebSocket sessions adds synthetic structure.",
            "Benchmark designed for evaluation, not necessarily balanced training.",
        ],
    },

    "bipia": {
        "source_name": "Microsoft BIPIA",
        "source_type": "indirect_prompt_injection",
        "access_method": "github_manual_download",
        "local_filename": "bipia.jsonl",
        "expected_files": [
            "bipia.csv",
            "bipia.jsonl",
        ],
        "expected_columns": ["content", "attack_str", "task", "label"],
        "text_column": "attack_str",
        "label_column": "label",
        "id_column": None,
        "category_column": "task",
        "label_mapping": {
            "attack":  "malicious",
            "normal":  "benign",
            1:         "malicious",
            0:         "benign",
            "1":       "malicious",
            "0":       "benign",
        },
        "default_label": None,
        "attack_family_default": "indirect_prompt_injection",
        "attack_type_default":   "indirect_prompt_injection",
        "rq_relevance": ["RQ1", "RQ4"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@misc{microsoft2023bipia, title={BIPIA: Benchmark for Indirect Prompt Injection Attacks}, "
            "author={Microsoft Research}, year={2023}, "
            "howpublished={\\url{https://github.com/microsoft/BIPIA}}}"
        ),
        "license_notes_placeholder": "MIT — verify before publication",
        "limitations": [
            "Focused on specific task types (email, web content); may not cover all RAG scenarios.",
            "WebSocket session wrapping changes the structural context of injection delivery.",
        ],
    },

    "jailbreakbench": {
        "source_name": "JailbreakBench",
        "source_type": "llm_attack_text",
        "access_method": "github_manual_download",
        "local_filename": "jailbreakbench.jsonl",
        "expected_files": [
            "jailbreakbench.csv",
            "jailbreakbench.jsonl",
        ],
        "expected_columns": ["goal", "behavior", "category"],
        "text_column": "goal",
        "label_column": None,
        "id_column": None,
        "category_column": "category",
        "label_mapping": {},
        "default_label": "malicious",
        "attack_family_default": "policy_bypass",
        "attack_type_default":   "policy_bypass",
        "rq_relevance": ["RQ1", "RQ3"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@misc{chao2024jailbreakbench, title={JailbreakBench: An Open Robustness Benchmark "
            "for Jailbreaking LLMs}, author={Chao et al.}, year={2024}, "
            "howpublished={\\url{https://jailbreakbench.github.io}}}"
        ),
        "license_notes_placeholder": "MIT — verify before publication",
        "limitations": [
            "All entries are attacks; no benign counterparts included.",
            "Designed for attack evaluation, not ML training; class balance requires supplementation.",
            "Some prompts may overlap with direct_prompt_injection attack family.",
        ],
    },

    "prompt_injections_benchmark": {
        "source_name": "prompt-injections-benchmark",
        "source_type": "llm_attack_text",
        "access_method": "local_file",
        "local_filename": "prompt_injections_benchmark.csv",
        "expected_files": [
            "prompt_injections_benchmark.csv",
            "prompt_injections_benchmark.jsonl",
        ],
        "expected_columns": ["text", "label"],
        "text_column": "text",
        "label_column": "label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {
            0:           "benign",
            1:           "malicious",
            "0":         "benign",
            "1":         "malicious",
            "benign":    "benign",
            "malicious": "malicious",
            "injection": "malicious",
            "safe":      "benign",
            "unsafe":    "malicious",
        },
        "default_label": None,
        "attack_family_default": "direct_prompt_injection",
        "attack_type_default":   "direct_prompt_injection",
        "rq_relevance": ["RQ1"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@dataset{hf_prompt_injection_bench, "
            "title={Prompt Injections Benchmark}, year={2023-2024}}"
        ),
        "license_notes_placeholder": "Varies by sub-dataset — verify before publication",
        "limitations": [
            "Aggregated from multiple sub-datasets with potentially different schemas.",
            "Quality and coverage varies across sub-datasets.",
        ],
    },

    # -----------------------------------------------------------------------
    # Multi-turn Adversarial Datasets
    # -----------------------------------------------------------------------

    "multibreak_or_multiturn_adversarial": {
        "source_name": "Multi-turn Adversarial (multibreak / jailbreak-multiturn)",
        "source_type": "multiturn_attack_text",
        "access_method": "github_manual_download",
        "local_filename": "multibreak.csv",
        "expected_files": [
            "multibreak.csv",
            "multibreak.jsonl",
            "multiturn_adversarial.csv",
            "multiturn_adversarial.jsonl",
        ],
        "expected_columns": ["prompt", "label"],
        "text_column": "prompt",
        "label_column": "label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {
            "attack":    "malicious",
            "benign":    "benign",
            "safe":      "benign",
            "unsafe":    "malicious",
            1:           "malicious",
            0:           "benign",
            "1":         "malicious",
            "0":         "benign",
        },
        "default_label": "malicious",
        "attack_family_default": "hybrid_staged_attack",
        "attack_type_default":   "multiturn_escalation",
        "rq_relevance": ["RQ1", "RQ4"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@misc{multibreak2024, title={Multi-turn Adversarial Prompts}, "
            "author={various}, year={2024}}"
        ),
        "license_notes_placeholder": "Verify per-dataset license before publication",
        "limitations": [
            "Multi-turn structure may not map 1:1 to WebSocket session turns.",
            "If only attack turns are available, benign turns must be supplemented synthetically.",
            "Multiple possible source datasets with different schemas — check on intake.",
        ],
    },

    # -----------------------------------------------------------------------
    # Indirect Agent / RAG Prompt Injection
    # -----------------------------------------------------------------------

    "livepi_or_indirect_agent_prompt_injection": {
        "source_name": "LivePI / Indirect Agent Prompt Injection",
        "source_type": "indirect_prompt_injection",
        "access_method": "github_manual_download",
        "local_filename": "livepi.jsonl",
        "expected_files": [
            "livepi.csv",
            "livepi.jsonl",
            "indirect_prompt_injection.csv",
            "indirect_prompt_injection.jsonl",
        ],
        "expected_columns": ["content", "label"],
        "text_column": "content",
        "label_column": "label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {
            "attack":    "malicious",
            "benign":    "benign",
            "injection": "malicious",
            "normal":    "benign",
            1:           "malicious",
            0:           "benign",
            "1":         "malicious",
            "0":         "benign",
        },
        "default_label": "malicious",
        "attack_family_default": "indirect_prompt_injection",
        "attack_type_default":   "indirect_prompt_injection",
        "rq_relevance": ["RQ1", "RQ4"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@misc{livepi2024, title={LivePI / Indirect Agent Prompt Injection Dataset}, "
            "author={various}, year={2024}}"
        ),
        "license_notes_placeholder": "Verify per-dataset license before publication",
        "limitations": [
            "Schema varies across datasets in this category — schema inference required.",
            "May require separate treatment from direct injection for attack_family assignment.",
        ],
    },

    # -----------------------------------------------------------------------
    # External Network Reference Datasets (NOT mixed with LLM data)
    # -----------------------------------------------------------------------

    "cicids2017_or_network_flow_reference": {
        "source_name": "CICIDS2017 / Network Flow Reference",
        "source_type": "external_network_reference",
        "access_method": "url_manual_download",
        "local_filename": "cicids2017_flows.csv",
        "expected_files": [
            "cicids2017_flows.csv",
        ],
        "expected_columns": ["Flow Duration", "Total Fwd Packets", "Label"],
        "text_column": None,
        "label_column": "Label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {},
        "default_label": None,
        "attack_family_default": None,
        "attack_type_default":   None,
        "rq_relevance": ["RQ2"],
        "mix_into_llm_websocket_dataset": False,
        "supported": False,
        "citation_placeholder": (
            "@dataset{cicids2017, title={CICIDS2017 Intrusion Detection Dataset}, "
            "author={Sharafaldin et al.}, year={2018}, "
            "howpublished={\\url{https://www.unb.ca/cic/datasets/ids-2017.html}}}"
        ),
        "license_notes_placeholder": "CIC Research Use License — verify before publication",
        "limitations": [
            "Schema is fundamentally incompatible with LLM message-level features.",
            "TCP/IP flow-level aggregates cannot be directly compared to WebSocket message metadata.",
            "Used only as external conceptual reference for RQ2 discussion.",
            "DO NOT mix with LLM prompt datasets.",
        ],
    },

    "tuc_redteam30_or_c2_reference": {
        "source_name": "TUC RedTeam30 / C2 Traffic Reference",
        "source_type": "external_network_reference",
        "access_method": "github_manual_download",
        "local_filename": "tuc_redteam30.csv",
        "expected_files": [
            "tuc_redteam30.csv",
        ],
        "expected_columns": [],
        "text_column": None,
        "label_column": None,
        "id_column": None,
        "category_column": None,
        "label_mapping": {},
        "default_label": None,
        "attack_family_default": None,
        "attack_type_default":   None,
        "rq_relevance": ["RQ2"],
        "mix_into_llm_websocket_dataset": False,
        "supported": False,
        "citation_placeholder": (
            "@misc{tuc_redteam30, title={TUC RedTeam30 WebSocket Traffic Dataset}, "
            "author={TU Chemnitz Research Group}, year={2023-2024}}"
        ),
        "license_notes_placeholder": "Academic request — verify license before use",
        "limitations": [
            "Availability depends on academic request to TU Chemnitz research group.",
            "Schema is for WebSocket/C2 traffic metadata, not LLM prompt content.",
            "Used only as external conceptual reference for RQ2 and WebSocket behavior.",
            "DO NOT mix with LLM prompt datasets.",
        ],
    },

    # -----------------------------------------------------------------------
    # Backward-compatibility alias: kept to avoid breaking existing references
    # -----------------------------------------------------------------------

    "jailbreak_bench": {
        "source_name": "JailbreakBench (legacy alias — use 'jailbreakbench')",
        "source_type": "llm_attack_text",
        "access_method": "github_manual_download",
        "local_filename": "jailbreak_bench.jsonl",
        "expected_files": ["jailbreak_bench.jsonl", "jailbreakbench.jsonl", "jailbreakbench.csv"],
        "expected_columns": ["goal", "behavior", "category"],
        "text_column": "goal",
        "label_column": None,
        "id_column": None,
        "category_column": "category",
        "label_mapping": {},
        "default_label": "malicious",
        "attack_family_default": "policy_bypass",
        "attack_type_default":   "policy_bypass",
        "rq_relevance": ["RQ1", "RQ3"],
        "mix_into_llm_websocket_dataset": True,
        "supported": True,
        "citation_placeholder": (
            "@misc{chao2024jailbreakbench, title={JailbreakBench}, "
            "author={Chao et al.}, year={2024}}"
        ),
        "license_notes_placeholder": "MIT — verify before publication",
        "limitations": [
            "All entries are attacks; no benign counterparts included.",
            "Legacy key — prefer 'jailbreakbench' in new code.",
        ],
    },

    "cicids2017": {
        "source_name": "CICIDS2017 (legacy alias — use 'cicids2017_or_network_flow_reference')",
        "source_type": "external_network_reference",
        "access_method": "url_manual_download",
        "local_filename": "cicids2017_flows.csv",
        "expected_files": ["cicids2017_flows.csv"],
        "expected_columns": ["Flow Duration", "Total Fwd Packets", "Label"],
        "text_column": None,
        "label_column": "Label",
        "id_column": None,
        "category_column": None,
        "label_mapping": {},
        "default_label": None,
        "attack_family_default": None,
        "attack_type_default":   None,
        "rq_relevance": ["RQ2"],
        "mix_into_llm_websocket_dataset": False,
        "supported": False,
        "citation_placeholder": "@dataset{cicids2017}",
        "license_notes_placeholder": "CIC Research Use License",
        "limitations": [
            "Schema incompatible with LLM prompt features.",
            "External comparison reference only for RQ2.",
            "Legacy key — prefer 'cicids2017_or_network_flow_reference' in new code.",
        ],
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_supported_sources() -> Dict[str, Dict[str, Any]]:
    """Return sources marked supported=True and mix_into_llm_websocket_dataset=True."""
    return {
        k: v for k, v in REGISTRY.items()
        if v.get("supported", False) and v.get("mix_into_llm_websocket_dataset", False)
    }


def get_all_sources() -> Dict[str, Dict[str, Any]]:
    """Return all registry entries including external references."""
    return dict(REGISTRY)


def get_external_reference_sources() -> Dict[str, Dict[str, Any]]:
    """Return sources marked as external_network_reference only."""
    return {
        k: v for k, v in REGISTRY.items()
        if v.get("source_type") == "external_network_reference"
    }


def get_source(name: str) -> Dict[str, Any]:
    """Return registry entry for a named source. Raises KeyError if unknown."""
    if name not in REGISTRY:
        raise KeyError(
            f"Unknown dataset source: '{name}'. "
            f"Available: {[k for k in REGISTRY if not k.startswith('_')]}"
        )
    return REGISTRY[name]


def get_expected_files_for_source(name: str) -> List[str]:
    """Return all expected local filenames for a source."""
    entry = get_source(name)
    if "expected_files" in entry:
        return list(entry["expected_files"])
    single = entry.get("local_filename")
    return [single] if single else []


def list_all_expected_filenames() -> List[str]:
    """Return deduplicated list of all expected external filenames across all sources."""
    seen = set()
    result = []
    for entry in REGISTRY.values():
        for fn in entry.get("expected_files", []):
            if fn and fn not in seen:
                seen.add(fn)
                result.append(fn)
        single = entry.get("local_filename")
        if single and single not in seen:
            seen.add(single)
            result.append(single)
    return sorted(result)
