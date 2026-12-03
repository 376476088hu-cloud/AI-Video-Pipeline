# AI-Video-Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://img.shields.io/badge/CI-weekly%20syntax%20check-informational.svg)](.github/workflows/ci-build.yml)
[![Status](https://img.shields.io/badge/status-pre--alpha%20scaffold-orange.svg)](#project-status)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](#license)

**AI-Video-Pipeline** is an open-source, multimodal workflow framework for automating AI-generated video and serialized motion comics (manju / webtoon-style short dramas). It takes a short story outline through three main stages:

1. **Long-form prompt expansion**: turns a brief synopsis into scene-by-scene, shot-level prompts.
2. **Character facial consistency tracking**: keeps each character's identity stable across shots and episodes.
3. **Concurrent render scheduling**: sends shot render jobs to a pool of generation backends with priority, retry, and resource-aware scheduling.

## Project Status

> **Pre-alpha scaffold.** This repository currently contains the architecture skeleton (`engine.py`). Its classes define the interfaces, data flow, and logging, and every model call is a **simulated placeholder**: no real LLM, face embedding model, or video diffusion backend is wired in yet. The interfaces are meant to be stable so contributors can plug in real implementations one stage at a time.

## Architecture

```mermaid
flowchart LR
    A["Story Outline"] --> B["PromptBuilder<br/>long-form prompt expansion"]
    B --> C["Shot List<br/>scene / shot prompts"]
    C --> D["FaceConsistencyTracker<br/>character identity registry"]
    D --> E["VideoRenderer<br/>concurrent render scheduler"]
    E --> F["Rendered Clips"]
    F --> G["PipelineOrchestrator<br/>assembly and report"]
```

## Core Components

| Component | Responsibility | Current Implementation |
| :--- | :--- | :--- |
| `PromptBuilder` | Expands a story outline into structured scenes and shots with camera, lighting, style, and character tags. | Template-based simulation |
| `FaceConsistencyTracker` | Registers character reference identities, attaches identity anchors to each shot, and scores cross-shot consistency. | Deterministic mock embeddings and scores |
| `VideoRenderer` | Schedules shot render jobs across concurrent workers with priority ordering and bounded retries. | `ThreadPoolExecutor` with simulated render latency |
| `PipelineOrchestrator` | Wires all stages together and produces an end-of-run summary. | Fully functional orchestration over the mock stages |

## Quick Start

### Prerequisites

- Python **3.10+** (the scaffold uses the standard library only)

### Run the Simulated Pipeline

```bash
# Run the end-to-end simulated pipeline with default settings
python engine.py

# Customize the number of scenes, shots per scene, and concurrent render workers
python engine.py --scenes 3 --shots-per-scene 4 --workers 6

# Verbose debug logging
python engine.py --log-level DEBUG
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--title` | `The Last Lantern` | Working title of the episode. |
| `--scenes` | `2` | Number of scenes to generate from the outline. |
| `--shots-per-scene` | `3` | Number of shots generated per scene. |
| `--workers` | `4` | Maximum number of concurrent render workers. |
| `--seed` | `42` | Random seed for reproducible simulated runs. |
| `--log-level` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

## Compute Requirements and Benchmarking

Moving from the simulated scaffold to real backends depends on **substantial LLM compute for benchmarking**. The planned benchmark work includes:

- **Prompt expansion quality**: comparing several LLMs on turning short outlines into long, coherent, shot-level prompts. A single episode can need dozens to hundreds of long-context generations, and every benchmark round repeats this across models and prompt strategies.
- **Consistency evaluation**: using LLM and vision-language judges to score character identity, wardrobe, and scene continuity across shots.
- **Throughput and latency profiling**: stress-testing the concurrent scheduler against real model APIs to measure queueing behavior, rate-limit handling, and cost per finished minute of video.

Benchmark methodology, datasets, and results will be published in this repository as they are produced.

## Roadmap

- [x] Architecture skeleton and simulated end-to-end pipeline
- [x] Weekly CI syntax check via GitHub Actions
- [ ] Pluggable LLM backend interface for `PromptBuilder`
- [ ] Real face embedding backend for `FaceConsistencyTracker`
- [ ] Video generation backend adapters for `VideoRenderer`
- [ ] Reproducible benchmark suite and published results

## Project Structure

```text
AI-Video-Pipeline/
├── .github/
│   └── workflows/
│       └── ci-build.yml    # Weekly (Wednesday) syntax check: python -m py_compile engine.py
├── engine.py               # Core pipeline skeleton with simulated stages
└── README.md               # Project documentation
```

## Continuous Integration

`.github/workflows/ci-build.yml` runs every **Wednesday at 02:00 UTC** (`cron: "0 2 * * 3"`) and can also be started manually (`workflow_dispatch`). It runs a basic syntax check:

```bash
python -m py_compile engine.py
```

## Contributing

Contributions are welcome, especially real backend adapters behind the existing class interfaces. Please keep new stages behind the same method signatures so the orchestrator stays backend-agnostic.

## License

Released under the [MIT License](https://opensource.org/licenses/MIT).
