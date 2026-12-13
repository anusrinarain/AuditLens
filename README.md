# AuditLens — ISO/IEC 27001:2022 Compliance Audit Platform

AuditLens is a local-first security compliance audit application built with Python and Gradio. It combines structured framework retrieval, hybrid retrieval over client policy documents, multi-model LLM inference through Ollama, consensus merging, hallucination checks, confidence scoring, and report export.

> **Important:** This repository contains the application source code. The required framework knowledge-base file `data/framework/iso27001_2022.json` is not included in the supplied source archive. The Docker files referenced by the original documentation were also not present in that archive. See **Required framework data** and **Deployment status** below.

## Capabilities

- **Framework retrieval:** OKF (Ontology Knowledge Framework) with exact clause lookup, hierarchy expansion, and BM25 lexical retrieval.
- **Client-document RAG:** PDF parsing, section-aware chunking, embeddings, Qdrant vector storage, BM25/vector hybrid retrieval, and cross-encoder reranking.
- **LLM orchestration:** parallel inference against configured Ollama models.
- **Analysis safeguards:** consensus merging, hallucination checks, and weighted confidence scoring.
- **Outputs:** Excel, Word, and JSON audit reports.
- **Interface:** Gradio application.

## Architecture

```text
Audit query
  └── Query interpretation and scope selection
       ├── ISO framework evidence
       │    └── OKF ontology → exact clause / hierarchy / BM25 retrieval
       └── Client policy evidence
            └── PDF extraction → chunking → embeddings + Qdrant
                 └── BM25 + vector retrieval → cross-encoder reranking
                      └── Prompt construction
                           └── Parallel Ollama inference
                                └── Consensus merging
                                     └── Hallucination checks
                                          └── Confidence scoring
                                               └── Excel / Word / JSON reports
```

## Repository layout

```text
AuditLens/
├── api/                 # Main audit pipeline
├── chat/                # Audit assistant
├── chunking/            # Section-aware document chunking
├── confidence/          # Confidence scoring
├── config/              # Central configuration
├── consensus/           # Multi-model consensus
├── embeddings/          # Embedding model integration
├── ingestion/           # PDF and framework ingestion
├── llm/                 # Query interpretation and Ollama orchestration
├── okf/                 # Ontology knowledge framework
├── prompts/             # Prompt construction
├── reporting/            # Excel / Word / JSON export
├── reranking/           # Cross-encoder reranking
├── retrieval/           # Hybrid retrieval
├── ui/                  # Gradio UI
├── utils/               # Shared utilities
├── validation/          # Hallucination validation
├── vectorstore/         # Qdrant persistence
├── data/framework/      # Local framework JSON goes here (not included)
├── main.py
├── requirements.txt
└── LICENSE
```

## Prerequisites

- Python 3.10 or 3.11 recommended for dependency compatibility; use a clean virtual environment.
- Ollama installed and running locally.
- Sufficient RAM/VRAM and disk space for the selected embedding, reranking, and LLM models.
- The framework JSON described below.

The configured Ollama models are defined in `config/settings.py`. Model names and hardware requirements depend on your machine. Pull the models you intend to use with `ollama pull <model-name>`.

## Local setup

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Required framework data

The default ISO framework source is expected at:

```text
data/framework/iso27001_2022.json
```

Create the directory if needed and place a copy of the framework JSON there. The supplied ZIP did **not** contain this file. The application cannot complete its intended ISO 27001 OKF workflow until this required data file is supplied.

Only use framework content you are legally entitled to use. Do not commit ISO-published standards or derived content to a public repository unless your licence expressly permits redistribution. Keep locally licensed files out of Git using the included `.gitignore`.

## Ollama setup

1. Install Ollama from its official website.
2. Start the Ollama service.
3. Review `OLLAMA_MODELS` and `OLLAMA_BASE_URL` in `config/settings.py`.
4. Pull the models configured for your intended workflow, for example:

```bash
ollama pull qwen2.5:14b
ollama pull llama3.1:8b
ollama pull mistral
```

Use the exact model identifiers configured in your local `config/settings.py`. The full multi-model configuration can require substantial disk space and compute.

## Run

Validate the framework data:

```bash
python main.py --ingest-iso
```

Launch the Gradio UI:

```bash
python main.py
```

The UI address/port is printed by the application. The default configuration in this codebase uses a local Gradio server.

## Deployment status and limitations

- This is a **local-first application**, not a one-click hosted web app.
- The inference layer calls a local Ollama endpoint. A cloud deployment therefore needs a reachable Ollama service with adequate compute, or a separately engineered hosted-model adapter.
- The original ZIP did not include `Dockerfile`, Docker Compose configuration, or the `docker-run.sh` script referenced by its original README. This README intentionally does not claim Docker deployment is ready.
- The framework JSON is required at runtime but is not included.
- No live cloud deployment or clean-machine end-to-end test is claimed by this repository preparation.
- Review security, authentication, data retention, resource limits, and privacy controls before exposing the application to users.

## Security and privacy

The default architecture sends inference requests to the configured Ollama endpoint. If you change that endpoint or add a hosted LLM provider, policy documents or extracted text may leave the local machine. Do not process confidential documents unless you have authorisation and have reviewed the provider's data-handling terms.

Never commit API keys, credentials, private client policies, generated reports, local vector stores, or licensed framework files.

## License

See [`LICENSE`](LICENSE). Confirm that you have the right to redistribute all source code and third-party assets before making this repository public.
