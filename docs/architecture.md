# System Architecture

## High-Level Data Flow

```mermaid
flowchart TD
    A["Image / Video Upload"] --> B["Input Validation (format, size, corruption)"]
    B -->|Image| C["Face Detection & 1.3x Crop"]
    B -->|Video| V["Frame Extraction (interval & max_frames)"]
    V --> C
    C --> Q["Quality Assessment"]
    C --> M["Shared XceptionNet Classifier"]
    M --> P["Raw Logits & Probabilities"]
    P -->|Video| AGG["Evidence Aggregation (Mean / Median / Robust) + Disagreement"]
    P -->|Image| CAL["Temperature Scaling Calibration"]
    AGG --> CAL
    Q --> REL["Reliability Engine"]
    CAL --> REL
    REL --> OUT["REAL / FAKE / UNCERTAIN + Explanation"]
    M --> XAI["Grad-CAM (conv4 layer)"]
    XAI --> UI["Streamlit Dashboard"]
    OUT --> UI
```

## Module Responsibilities

| Package | Responsibility |
|---|---|
| `src/utils/` | Path resolution, YAML config loading, env overrides, logging, seeding, device selection, upload validation |
| `src/preprocessing/` | Safe image/video loading, controlled degradations, face detection/cropping, transforms, quality metrics, dataset discovery & grouped splitting |
| `src/models/` | `XceptionNet`, optional `LightweightBaselineCNN`, factory, two-stage trainer, checkpoint saving/loading, inference wrapper |
| `src/explainability/` | Grad-CAM hook engine, overlay rendering, saving, and limitation disclaimer |
| `src/video/` | Frame evidence record, aggregation policies (`mean`, `median`, `robust`), disagreement metrics, representative frame selection |
| `src/reliability/` | Temperature scaling, ECE, Brier score, reliability bin data, 3-way reliability engine, validation threshold fitting, risk-vs-coverage |
| `src/evaluation/` | Experiment runners (A–D), matplotlib visualization generators, honest Markdown summary report |
| `src/pipeline.py` | Orchestrates image and video analysis end-to-end |
| `app/` | Streamlit multipage UI (`app.py`, `ui_helpers.py`, `app_pages/*`) |
