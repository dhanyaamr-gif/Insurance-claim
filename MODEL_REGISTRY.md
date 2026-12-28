# Model Registry

| Model | Module | Purpose | Training requirement | Initial evaluation |
|---|---|---|---|---|
| YOLOv8n-seg (component, EXP-01) | Carparts-Seg | Initial vehicle-component instance-segmentation baseline | Prepared in `notebooks/04_component_segmentation_training.ipynb`; manual Google Colab GPU run pending. Initial config: pretrained `yolov8n-seg.pt`, 50 epochs, 640, batch 8, patience 15, optimizer auto, seed 42, AMP requested. No local CPU training. | Pending actual run: box and mask precision/recall/F1, mAP@50, mAP@50:95, per-class AP, losses, validation latency, GPU memory, training duration; test remains locked until selection |
| YOLOv8n-seg (damage) | CarDD | Damage instance segmentation | Independent model; blocked until PIC Lab approval, annotation validation and processed split preparation; Colab GPU only | Same segmentation metrics, per-class damage AP and independent test results |
| YOLOv8n detection | Accident photographs | Optional future damage-detection baseline | Not selected for initial Stage 2.2; transfer learning only after source labels/rights are validated | Precision, recall, F1, mAP@50, mAP@50:95, per-class AP, latency |
| YOLOv8s / YOLOv8m detection | Accident photographs | Optional capacity comparisons | Deferred; compare only after a validated baseline and approved GPU budget | Same detection metrics, latency and peak VRAM |
| YOLOv8s-seg / YOLOv8m-seg | Accident photographs | Optional segmentation capacity comparisons | Deferred until baseline evaluation and resource review | Same segmentation metrics, runtime and memory |
| YOLOv8s-seg / YOLOv8m-seg | Accident photographs | Optional segmentation capacity comparison | Only if the baseline and cloud VRAM/resource budget justify it | Same segmentation metrics, runtime and memory |
| Qwen2.5-VL-7B-Instruct | Accident photographs | Constrained, source-grounded visual description after CV output | Pretrained inference baseline; no fine-tuning planned initially | Human-reviewed correctness, unsupported-claim rate, omission/abstention, JSON validity, latency |
| SHA-256 + perceptual hash | Image integrity | Exact and near-duplicate indicators; not a trained classifier | No model training | Exact match correctness; near-duplicate pair precision/recall at validation-selected threshold |
| Spatial mask/box association | Damage-to-component association | Associate damage region to a visible part with conservative abstention | No training; thresholds calibrated on paired expert labels | Exact accuracy, macro-F1, abstention coverage, end-to-end accuracy |
| Severity classifier (candidate, not selected) | Visible severity | Predict rubric-defined exterior-visible severity only | Blocked until object-level expert labels and rubric are validated | Macro-F1, weighted kappa, calibration, abstention/coverage |
| YOLOv8n | Accident photographs | Detection baseline | Train | Precision, recall, F1, mAP@50, mAP@50:95, per-class, latency |
| YOLOv8s | Accident photographs | Detection comparison | Optional | Same as YOLOv8n plus resource comparison |
| YOLOv8m | Accident photographs | Detection comparison | Optional | Same as YOLOv8n plus resource comparison |
| YOLOv8-seg | Accident photographs | Damaged-region segmentation | Train if suitable masks exist | IoU, mask precision/recall, per-class mAP |
| Qwen2.5-VL | Images/invoices/police/policy | Context and structured extraction | Pretrained first; fine-tune only on measured deficit | Schema validity, groundedness, field accuracy |
| PaddleOCR | Documents | OCR baseline | Pretrained first | CER, WER, field and page accuracy |
| PP-Structure | Invoices/policies | Layout and table extraction | Pretrained first | Table and source-reference accuracy |
| Qwen2.5-Instruct | RAG/GraphRAG | Structured reasoning and generation | Pretrained first | Answer correctness, faithfulness, citation accuracy |
| BGE-M3 | Policy RAG | Dense embeddings | Pretrained first | Recall@K, precision@K, MRR |
| BGE-Reranker-v2-M3 | Policy RAG | Hybrid retrieval reranking | Pretrained first | Retrieval gains and reranking MRR |
| spaCy | Police reports | Linguistic preprocessing/NER support | Configurable; add domain entities only as needed | Entity precision/recall/F1 |
| XGBoost Classifier | Fraud risk | Optional fraud probability | Only with representative labels | Precision, recall, F1, PR-AUC, ROC-AUC, FPR, calibration, SHAP |
| Linear Regression | Cost benchmark | Interpretable baseline | Verified prices | MAE, RMSE, MAPE, R2, residuals |
| Random Forest | Cost benchmark | Nonlinear comparison | Verified prices | MAE, RMSE, MAPE, R2, intervals |
| XGBoost Regressor | Cost benchmark | Gradient-boosted comparison | Verified prices | MAE, RMSE, MAPE, R2, intervals |
| CatBoost Regressor | Cost benchmark | Categorical-feature comparison | Verified prices | MAE, RMSE, MAPE, R2, intervals |
| Isolation Forest | Cost benchmark | Unusual price detection | Verified prices only | Anomaly precision/recall if labels exist |
| Neo4j/GraphRAG | Cross evidence | Retrieval and relationship reasoning | Retrieval pipeline, not trainable model | Contradiction and citation correctness |
| BM25 | Policy RAG | Sparse retrieval | Index build, no model training | Recall@K, precision@K, MRR |

## Model controls

- Separate configs and checkpoints by model and dataset version.
- Random seed: 42 unless a recorded experiment states otherwise.
- Save training/validation loss, checkpoints, metrics, hardware and latency.
- Stage 2.3 training must use Google Colab GPU; notebook fails closed if CUDA is unavailable. Use trained EXP-01 weights for local inference; do not substitute the pretrained base model.
- Do not use the test split during model selection. No EXP-01 metrics or checkpoint are registered until actual Colab results are provided.
- Never report synthetic-only performance as real-world model performance.
