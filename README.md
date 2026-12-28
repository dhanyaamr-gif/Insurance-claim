# Multimodal Autonomous Insurance Claims Investigator

A model-first, modular system for producing explainable insurance claim investigation recommendations from accident photographs, repair invoices, police reports and insurance policy documents.

## Current implementation status

Phase 1 is initialized. No training, large dataset download or frontend development is included.

The system will never automatically approve or reject a claim or accuse a claimant of fraud. Outputs are evidence summaries and human-review recommendations.

## Hardware baseline

The initial inspection found:

- Python: 3.10.0
- Dedicated NVIDIA GPU: not visible
- Torch: installed
- Free disk space: about 58.77 GB
- Default execution: CPU

Actual GPU support must be confirmed before training.

## Setup

```powershell
py -3.10 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python main.py
python -m pytest tests -v
```

Docker-backed services are needed only for RAG and GraphRAG work:

```powershell
docker compose up -d qdrant neo4j
```

## Project layout

See `DEVELOPMENT_ROADMAP.md` for the implementation sequence. The `src/` directories correspond to the four evidence modules, policy RAG, graph intelligence, cost benchmarking, fraud assessment and integration pipeline.

Datasets, model weights and extracted sensitive documents are excluded from Git.

## Safety and evidence boundaries

- Photographs support only visible damage observations.
- Missing evidence produces `INSUFFICIENT_EVIDENCE`, not an automatic fraud conclusion.
- Cost anomalies require human review.
- Policy decisions require linked clause references.
- Police reports are not mandatory and do not establish document authenticity.
- Personal information and uploaded documents must be treated as sensitive and untrusted.
