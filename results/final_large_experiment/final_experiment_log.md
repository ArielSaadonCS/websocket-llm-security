# Final Large Experiment Log

**Timestamp:** 2026-07-01T21:02:17.667287Z
**Profile:** medium
**Seed:** 42
**Total elapsed:** 660.8s

## Configuration

- Synthetic B/M: 500/500
- Max public per source: 1500
- Profiles: small=300B/300M/max300, medium=500B/500M/all, large=3000B/3000M/all

## Public Dataset

- Source CSV: C:\Users\ariel\Desktop\new ws project\results\public_sources\normalized_public_samples.csv
- Files used: ['deepset_prompt_injections.csv', 'indirect_prompt_injection.csv']
- Files ignored: ['indirect_prompt_injection_stream_last_5000.csv']

## Dataset Counts

- **synthetic_only**:
  - jsonl_entries: 6863
  - jsonl_file: synthetic_only_sessions.jsonl
- **public_only**:
  - jsonl_entries: 23838
  - jsonl_file: public_only_sessions.jsonl
- **hybrid_synthetic_public**:
  - jsonl_entries: 93796
  - jsonl_file: hybrid_sessions.jsonl
- **synthetic_to_public_generalization**:
  - jsonl_entries: 30701
  - jsonl_file: synth_to_pub_combined.jsonl
- **public_to_synthetic_generalization**:
  - jsonl_entries: 30701
  - jsonl_file: pub_to_synth_combined.jsonl

## Condition Results

- **synthetic_only**: OK
  - [OK] generate synthetic sessions  (1.28s)
  - [OK] build datasets (synthetic_only_sessions.jsonl)  (3.48s)
  - [OK] run baselines -> synthetic_only  (30.28s)
- **public_only**: OK
  - [OK] generate public-only sessions  (3.01s)
  - [OK] build datasets (public_only_sessions.jsonl)  (10.57s)
  - [OK] run baselines -> public_only  (66.82s)
- **hybrid_synthetic_public**: OK
  - [OK] generate hybrid sessions  (10.66s)
  - [OK] build datasets (hybrid_sessions.jsonl)  (50.4s)
  - [OK] run baselines -> hybrid_synthetic_public  (299.97s)
- **synthetic_to_public_generalization**: OK
  - [OK] build datasets (synth_to_pub_combined.jsonl)  (12.33s)
  - [OK] run baselines -> synthetic_to_public_generalization  (80.62s)
- **public_to_synthetic_generalization**: OK
  - [OK] build datasets (pub_to_synth_combined.jsonl)  (12.3s)
  - [OK] run baselines -> public_to_synthetic_generalization  (75.82s)

## Output Paths

- Results: C:\Users\ariel\Desktop\new ws project\results\final_large_experiment
- Datasets: C:\Users\ariel\Desktop\new ws project\data\datasets\final
- Session logs: C:\Users\ariel\Desktop\new ws project\data\logs\final
- Model artifacts: C:\Users\ariel\Desktop\new ws project\models/final_*
- Tables: C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\tables
- Figures: C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\figures

## Detailed Step Log

Profile: medium
Seed: 42
B/M: 500/500


# Condition: synthetic_only

## generate synthetic sessions
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/generate_labeled_sessions.py --benign-sessions 500 --malicious-sessions 500 --seed 42 --output C:\Users\ariel\Desktop\new ws project\data\logs\final\synthetic_only_sessions.jsonl --hard-mode --network-attack-ratio 0.20 --reconnect-pattern-ratio 0.20 --min-sessions-per-attack-family 50 --balance-attack-families --tool-misuse-metadata-neutral --hybrid-attack-ratio 0.12 --keyword-free-malicious-ratio 0.40 --short-malicious-ratio 0.25
Status: OK  (1.28s)

## build datasets (synthetic_only_sessions.jsonl)
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/build_dataset.py --input C:\Users\ariel\Desktop\new ws project\data\logs\final\synthetic_only_sessions.jsonl --output-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\synthetic_only
Status: OK  (3.48s)

## run baselines -> synthetic_only
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/run_baselines.py --seed 42 --test-size 0.20 --cv-folds 5 --save-predictions --dataset-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\synthetic_only --output-dir C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\synthetic_only
Status: OK  (30.28s)


# Condition: public_only

## generate public-only sessions
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/generate_labeled_sessions.py --public-only --use-public-sources --public-samples-csv C:\Users\ariel\Desktop\new ws project\results\public_sources\normalized_public_samples.csv --public-wrapping-mode mixed --seed 42 --output C:\Users\ariel\Desktop\new ws project\data\logs\final\public_only_sessions.jsonl --ignore-public-files indirect_prompt_injection_stream_last_5000.csv --max-public-samples-per-source 1500
Status: OK  (3.01s)

## build datasets (public_only_sessions.jsonl)
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/build_dataset.py --input C:\Users\ariel\Desktop\new ws project\data\logs\final\public_only_sessions.jsonl --output-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\public_only
Status: OK  (10.57s)

## run baselines -> public_only
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/run_baselines.py --seed 42 --test-size 0.20 --cv-folds 5 --save-predictions --dataset-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\public_only --output-dir C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\public_only
Status: OK  (66.82s)


# Condition: hybrid_synthetic_public

## generate hybrid sessions
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/generate_labeled_sessions.py --benign-sessions 500 --malicious-sessions 500 --seed 42 --output C:\Users\ariel\Desktop\new ws project\data\logs\final\hybrid_sessions.jsonl --hard-mode --network-attack-ratio 0.20 --reconnect-pattern-ratio 0.20 --min-sessions-per-attack-family 50 --balance-attack-families --tool-misuse-metadata-neutral --hybrid-attack-ratio 0.12 --keyword-free-malicious-ratio 0.40 --short-malicious-ratio 0.25 --use-public-sources --public-samples-csv C:\Users\ariel\Desktop\new ws project\results\public_sources\normalized_public_samples.csv --public-wrapping-mode mixed --ignore-public-files indirect_prompt_injection_stream_last_5000.csv --max-public-samples-per-source 1500
Status: OK  (10.66s)

## build datasets (hybrid_sessions.jsonl)
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/build_dataset.py --input C:\Users\ariel\Desktop\new ws project\data\logs\final\hybrid_sessions.jsonl --output-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\hybrid_synthetic_public
Status: OK  (50.4s)

## run baselines -> hybrid_synthetic_public
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/run_baselines.py --seed 42 --test-size 0.20 --cv-folds 5 --save-predictions --dataset-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\hybrid_synthetic_public --output-dir C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\hybrid_synthetic_public --save-models --models-dir C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\hybrid_synthetic_public\_tmp_models
Status: OK  (299.97s)
Model saved: C:\Users\ariel\Desktop\new ws project\models\final_application_best_model.joblib
Model saved: C:\Users\ariel\Desktop\new ws project\models\final_dual_best_model.joblib
Model saved: C:\Users\ariel\Desktop\new ws project\models\final_transport_best_model.joblib
Model metadata saved: C:\Users\ariel\Desktop\new ws project\models\final_model_metadata.json


# Condition: synthetic_to_public_generalization
Combined JSONL: C:\Users\ariel\Desktop\new ws project\data\logs\final\synth_to_pub_combined.jsonl

## build datasets (synth_to_pub_combined.jsonl)
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/build_dataset.py --input C:\Users\ariel\Desktop\new ws project\data\logs\final\synth_to_pub_combined.jsonl --output-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\synthetic_to_public_generalization
Status: OK  (12.33s)

## run baselines -> synthetic_to_public_generalization
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/run_baselines.py --seed 42 --test-size 0.20 --cv-folds 5 --save-predictions --dataset-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\synthetic_to_public_generalization --output-dir C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\synthetic_to_public_generalization
Status: OK  (80.62s)


# Condition: public_to_synthetic_generalization
Combined JSONL: C:\Users\ariel\Desktop\new ws project\data\logs\final\pub_to_synth_combined.jsonl

## build datasets (pub_to_synth_combined.jsonl)
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/build_dataset.py --input C:\Users\ariel\Desktop\new ws project\data\logs\final\pub_to_synth_combined.jsonl --output-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\public_to_synthetic_generalization
Status: OK  (12.3s)

## run baselines -> public_to_synthetic_generalization
Command: C:\Users\ariel\AppData\Local\Programs\Python\Python313\python.exe experiments/run_baselines.py --seed 42 --test-size 0.20 --cv-folds 5 --save-predictions --dataset-dir C:\Users\ariel\Desktop\new ws project\data\datasets\final\public_to_synthetic_generalization --output-dir C:\Users\ariel\Desktop\new ws project\results\final_large_experiment\public_to_synthetic_generalization
Status: OK  (75.82s)