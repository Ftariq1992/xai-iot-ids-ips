# XAI-driven threat detection, vulnerability classification and automated remediation for heterogeneous IoT networks

Code accompanying the manuscript under review. This copy is anonymized for double-anonymous review.

## Requirements
Python 3.10+; `pip install -r requirements.txt` (XGBoost, LightGBM, SHAP, scikit-learn, pandas, matplotlib, openpyxl).

## Data
- ToN_IoT network dataset (`train_test_network.csv`): https://research.unsw.edu.au/projects/toniot-datasets
- CICIoT2023 (per-technique CSV folders): https://www.unb.ca/cic/datasets/iotdataset-2023.html

Set both paths in `paths.json`.

## Reproducing the paper
| Command | Produces |
|---|---|
| `python defence_pipeline.py --stage corpus` | Corpus sizes and duplicate rates (Table 4) |
| `--stage cic_main`, `--stage ton_main` | Tuning on a disjoint split, grouped 5-fold CV, significance tests (Tables 5, 6) |
| `--stage cic_diag` | Confusion matrices, collision analysis, 34-class and ablation runs (Fig. 2) |
| `--stage cic_natural` | Accuracy at corpus proportions on same and unseen capture files (Table 7) |
| `--stage cic_xai`, `--stage ton_xai`, `--stage xai_extra` | TreeSHAP stability, deletion and insertion curves, cost and latency (Table 8) |
| `--stage mapping_eval` | Technique agreement of the per-alert mapping (RQ4) |
| `--stage cic_loto`, `--stage cross_dataset`, `--stage cic_window` | Leave-one-technique-out, cross-dataset audit, window features |
| `--stage review_extras` | LightGBM TreeSHAP cost, per-instance deletion, multi-seed CV with Holm correction, benign PR/ROC operating points |

`run_all.*`, `run_extra.*` and `run_review.*` run the stages in sequence. Add `--quick` for a smoke test on tiny samples.
Every stage writes `results/<stage>/summary.txt` plus CSV tables. The random seed is fixed (42) unless a stage repeats over extra seeds.

## Mapping
`CIC_ATTACK_MAP`, `TON_ATTACK_MAP`, `ACTIONS` and `MITIGATIONS` near the top of `defence_pipeline.py` hold the taxonomy of Table 2: ATT&CK technique, the CWE entry linked through MITRE CAPEC, the ATT&CK mitigation IDs and the action family.
