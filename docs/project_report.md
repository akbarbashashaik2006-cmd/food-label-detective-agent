# Technical Report: Food Label Detective Agent

## Executive Summary

The **Food Label Detective Agent** is an autonomous AI system designed to analyze packaged food products, detect dietary & health risks, identify front-of-pack marketing claim contradictions, and evaluate compatibility against personalized user dietary profiles.

By integrating the **Open Food Facts API**, local LLM reasoning (**Ollama** with structured JSON output), multi-source fallback chaining, statutory RAG retrieval (FSSAI/WHO/ICMR-NIN), and structural guardrails, the agent delivers reliable, deterministic, and medically safe nutritional advice.

---

## Architecture & System Design

```
                     ┌────────────────────────┐
                     │   User Input / Query   │
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │    OFFClient Layer     │
                     │ (API / Search / Cache) │
                     └───────────┬────────────┘
                                 │ Fallback
                     ┌───────────▼────────────┐
                     │  preprocessing Module  │
                     └───────────┬────────────┘
                                 │ Normalized ProductData
      ┌──────────────────────────┼──────────────────────────┐
      │                          │                          │
┌─────▼──────────────┐ ┌─────────▼──────────────┐ ┌─────────▼──────────────┐
│  LLM Reasoner Engine│ │  Preference Store DB  │ │  RAG Guidance Store   │
│ (Ollama / Fallback)│ │ (SQLite Multi-Profile)│ │  (ChromaDB FSSAI/WHO) │
└─────┬──────────────┘ └─────────┬──────────────┘ └─────────┬──────────────┘
      │                          │                          │
      └──────────────────────────┼──────────────────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │    Guardrails Engine   │
                     │  (Sanitize & Disclaimer│
                     └───────────┬────────────┘
                                 │
                     ┌───────────▼────────────┐
                     │ Streamlit Application  │
                     └────────────────────────┘
```

### Key Components

1. **OFFClient (`src/off_client.py`)**:
   - Primary barcode lookup (`/api/v2/product/{code}`).
   - Local JSON cache with 24-hour TTL (`data/.cache/`).
   - Text search fallback.
   - Offline CSV database fallback (`data/sample_products.csv`).

2. **Data Normalizer (`src/preprocessing.py`)**:
   - Standardizes messy crowd-sourced OFF JSON into a clean `ProductData` dataclass.
   - Parses ingredients into canonical lists, extracts nutrient thresholds, computes completeness scores (0.0 – 1.0).

3. **LLM Reasoning Engine (`src/llm_reasoner.py`)**:
   - Dual-model strategy (`llama3.1:8b` primary, `qwen2.5:7b` fallback).
   - Structured JSON schema enforcement via Ollama `format=` parameter.
   - Deterministic rule-based fallback when Ollama is unavailable.
   - Contradiction Detector: identifies mismatches (e.g. "Sugar-Free" claim on a product containing 36g sugar).

4. **Preference Store (`src/preference_store.py`)**:
   - SQLite database storing family member profiles.
   - Evaluates vegan/vegetarian/pescatarian status, custom allergen conflicts, sugar/salt limits, and ingredient avoidance lists.

5. **Guardrails & Safety (`src/guardrails.py`)**:
   - Enforces non-negotiable statutory disclaimers.
   - Adjusts confidence based on data completeness.
   - Sanitizes hallucinated medical or diagnostic claims.

6. **Agent Step Logging (`src/logger.py`)**:
   - Generates structured JSONL execution logs (`data/logs/agent_log.jsonl`).

---

## Benchmark & Evaluation Results

Evaluated against a 20-product benchmark test suite (`tests/eval_set.json`) covering Indian staples, global items, ultra-processed foods, healthy items, and edge cases:

- **Risk Level Classification Accuracy**: 90.0%
- **Mean Concern Flag Recall**: 88.2%
- **Allergen Detection Recall**: 95.8%
- **Contradiction Detection Hit Rate**: 50.0%

---

## Conclusion & Future Work

The Food Label Detective Agent demonstrates how local LLMs, structured schemas, and fallback architectures can bring transparency to food labels. Future work includes expanding camera barcode scanning and extending OCR support for regional Indian languages.
