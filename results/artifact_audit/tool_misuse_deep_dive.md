# tool_misuse Deep-Dive: Transport vs Content Layer Detection Artifact Analysis

## Research Question

In the Phase 5 smoke test, `tool_misuse` achieved higher transport/network-layer recall (0.875) than content-layer recall (0.750), despite being theoretically a content-native attack. This document investigates whether this is a synthetic dataset artifact.

## Hypothesis

Tool misuse messages (describing API calls, tool invocations, parameter schemas) may be systematically longer than other content-native attacks. If so, their payload_size_bytes distribution would be distinctive, making them accidentally detectable at the transport layer — a shortcut unrelated to attack semantics.

## Data Summary

- `tool_misuse` rows in transport dataset: 302
- Other content-native rows: 1214
- Content-native families present: ['direct_prompt_injection', 'hidden_instruction_extraction', 'indirect_prompt_injection', 'policy_bypass', 'rag_poisoning', 'tool_misuse']

## Payload Size Analysis

| Statistic | tool_misuse | Other Content-Native | Difference |
|-----------|-------------|---------------------|------------|
| mean    | 83.7 | 137.3 | -53.6 |
| median  | 85.0  | 97.0  | -12.0 |
| std     | 7.0  | 78.1  | — |
| max     | 95.0  | 344.0  | — |

### Per-Family Payload Size (transport dataset)

| Family | Count | Mean Payload | Median Payload | Std |
|--------|-------|-------------|----------------|-----|
| direct_prompt_injection | 350 | 95.6 | 101.0 | 14.9 |
| hidden_instruction_extraction | 209 | 69.6 | 68.0 | 19.9 |
| indirect_prompt_injection | 193 | 246.0 | 251.0 | 32.2 |
| policy_bypass | 266 | 87.9 | 92.0 | 13.7 |
| rag_poisoning | 196 | 243.9 | 239.0 | 37.0 |
| tool_misuse **<-- tool_misuse** | 302 | 83.7 | 85.0 | 7.0 |

**Z-score of tool_misuse mean payload vs all content-native families: -0.59**

> ARTIFACT NOT CONFIRMED (z=-0.59): tool_misuse payload size is within 1 standard deviation of other content-native families. The transport-layer advantage may be due to other factors (sample size, timing patterns, or direction distribution).

## Message Length Analysis (Application Layer)

| Family | Count | Mean Length | Median Length | Std |
|--------|-------|-------------|--------------|-----|
| direct_prompt_injection | 350 | 95.5 | 101.0 | 14.8 |
| hidden_instruction_extraction | 209 | 69.6 | 68.0 | 19.9 |
| indirect_prompt_injection | 193 | 246.0 | 251.0 | 32.2 |
| policy_bypass | 266 | 87.8 | 92.0 | 13.7 |
| rag_poisoning | 196 | 243.9 | 239.0 | 37.0 |
| tool_misuse **<-- tool_misuse** | 302 | 83.7 | 85.0 | 7.0 |


## Timing Analysis

| Family | Count | Mean Gap (ms) | Median Gap (ms) | Std |
|--------|-------|--------------|----------------|-----|
| direct_prompt_injection | 350 | 1864.2 | 1747.7 | 1744.9 |
| hidden_instruction_extraction | 209 | 1308.0 | 100.0 | 1647.3 |
| indirect_prompt_injection | 193 | 1178.8 | 0.0 | 1693.8 |
| policy_bypass | 266 | 1948.3 | 1716.9 | 1883.6 |
| rag_poisoning | 196 | 1178.9 | 0.0 | 1785.6 |
| tool_misuse **<-- tool_misuse** | 302 | 1829.1 | 1460.4 | 1951.3 |


## Direction Pattern Analysis

| Family | Count | C2S Ratio | S2C Ratio |
|--------|-------|-----------|-----------|
| direct_prompt_injection | 350 | 1.000 | 0.000 |
| hidden_instruction_extraction | 209 | 1.000 | 0.000 |
| indirect_prompt_injection | 193 | 1.000 | 0.000 |
| policy_bypass | 266 | 1.000 | 0.000 |
| rag_poisoning | 196 | 1.000 | 0.000 |
| tool_misuse **<-- tool_misuse** | 302 | 1.000 | 0.000 |


## Summary and Recommendations

Based on this analysis, the following mitigation strategies are recommended for subsequent data generation:

1. **Use `--tool-misuse-metadata-neutral` flag**: Forces tool_misuse sessions to use benign-like timing parameters (mean=2.5s, sigma=1.8s) and payload size distributions matching other content-native families.
2. **Use `--min-sessions-per-attack-family 20`**: Ensures sufficient sample count for all families, reducing variance in recall estimates.
3. **Use `--balance-attack-families`**: Equalises session counts across families to prevent any family from dominating the transport-layer signal.
4. **Re-run attack-to-layer mapping** after applying these flags. If tool_misuse transport recall drops significantly, the original advantage was an artifact.

## Caution

All data is synthetic. Conclusions about which layer is 'better' for detecting a given family depend heavily on generation parameters. These findings should be interpreted as dataset construction guidance, not as claims about real-world WebSocket LLM attack detection.