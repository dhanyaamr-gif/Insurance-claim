# Development Roadmap

## Phase 1 — Initialization (current)

- Inspect workspace, runtime and hardware.
- Create the modular directory structure.
- Add dependency and environment plans.
- Add shared Pydantic schemas.
- Register datasets and models.
- Establish held-out test and no-leakage requirements.

## Phase 2 — Accident photographs

1. Acquire and validate Carparts-Seg; obtain CarDD approval before access.
2. Convert approved annotations to YOLO segmentation format and preserve original data/splits.
3. Check source/vehicle/accident grouping and duplicate leakage; do not claim identity separation without identifiers.
4. Train separate YOLOv8n-seg models for components and damage on an approved GPU after separate approval.
5. Evaluate each model with validation and its independent held-out test data and per-class metrics.
6. Consider VehiDE and larger YOLOv8-seg variants later for model improvement/external validation.
7. Integrate spatial mask association and Qwen2.5-VL only after both models are validated.

## Phase 3 — Document intelligence

1. Implement PDF/image type detection.
2. Compare PDF text extraction and OCR baselines.
3. Parse invoice fields and validate decimal arithmetic.
4. Extract police report entities and dates.
5. Preserve page and source references.

## Phase 4 — Policy RAG

1. Build clause-aware policy chunks.
2. Index with BGE-M3 and BM25.
3. Compare dense, BM25, hybrid and reranked retrieval.
4. Add policy-conditioned reasoning and deterministic financial rules.
5. Require citation coverage and fail closed with insufficient evidence.

## Phase 5 — Graph and cross-evidence intelligence

1. Normalize entities.
2. Build Neo4j claim evidence graph.
3. Implement controlled GraphRAG queries.
4. Add six independent verification modules.
5. Add rule-based fraud risk baseline.

## Phase 6 — Repair cost benchmarking

1. Collect verified prices by vehicle, component, region and method.
2. Build median database baseline.
3. Compare classical regressors.
4. Add Isolation Forest and robust statistical anomalies.
5. Report uncertainty and never reject solely from a benchmark deviation.

## Phase 7 — Optional fraud classifier

1. Require representative labelled investigation data.
2. Extract features from validated evidence outputs.
3. Train XGBoost and calibrate probabilities.
4. Use SHAP explanations.
5. Preserve real-world and synthetic-data distinctions.

## Phase 8 — Integrated evaluation

1. Add a scenario-based claim fixture.
2. Validate output schemas and provenance.
3. Run end-to-end error analysis.
4. Produce module-specific reports.
5. Stop before backend and frontend implementation.
