# Stateful RAG Platform: A Port & Adapters Modular Approach

<!-- repo-ledger:start -->

## Repository Contract

**Profile:** `python-service`<br>
**Status:** `active`<br>
**Surfaces:** `cli`, `http`, `mcp`, `library`

### Overview

Stateful RAG service with sparse, dense, and hybrid retrieval behind CLI, HTTP, and MCP surfaces.

### Surfaces & Features

- `retrieval-backend-matrix` — Sparse BM25, dense, and hybrid retrieval with SQLite document/history storage and optional FAISS or NumPy local vector indexing. (`implemented`; `cli`, `library`, `http`, `mcp`)
- `canonical-import` — Explicitly discriminated RepoGPT v6, chat-units v4, and Tr3v0r v2 imports with complete-run replacement evidence. (`implemented`; `cli`, `library`)
- `http-api` — FastAPI health, readiness, ask, import, and index-management endpoints. (`implemented`; `http`)
- `mcp-server` — Optional official-SDK stdio MCP server exposes pure search, generation, diagnostics, embeddings, document mutations, canonical import, rebuild and evaluation with native schemas and explicit effects. (`implemented`; `mcp`)

### Commands

- `make check` — Run format, lint, architecture, type, and test gates. (`make`)
- `rag` — Manage documents, retrieval, generation, evaluation, snapshots and native servers through explicit subcommands. (`console-script`)
- `make contract-check` — Validate the workspace contract and generated README block. (`make`)
- `make smoke-embedding-api-wheel` — Build and install a wheel outside the checkout and exercise the typed embedding API. (`make`)

### Stack & Dependencies

- Declared languages: `Python`
- Observed languages: `Python`
- Runtimes: `Python >=3.11,<3.13`
- Package managers: `uv`
- Frameworks: `FastAPI`, `FAISS`, `Pydantic`, `SQLAlchemy`

### Validation & Artifacts

- `make check`
- `make pre-commit`
- `make build`
- `make smoke-embedding-api-wheel`

### Integrations & Relations

- No integration hint declared; graph relations remain centralized.

### Status & Limitations

- External model providers and heavy dense extras are optional runtime dependencies.

<!-- repo-ledger:end -->

## 5.0.1 security maintenance

The MCP extra uses SDK 1.30.0 with protocol `2025-11-25`. Security dependency
floors cover the existing runtime, optional and developer closures; Python
3.11/3.12 and the public RAG contracts remain unchanged. Run the source, hook,
installed-wheel and canonical-producer gates against the exact candidate bytes.


[![Python 3.11-3.12](https://img.shields.io/badge/python-3.11--3.12-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.124+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](https://github.com/Intrinsical-AI/rag-prototype/actions)
[![Coverage](https://img.shields.io/badge/coverage-85%25%2B-green.svg)](https://github.com/Intrinsical-AI/rag-prototype)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://hub.docker.com/r/intrinsical/rag-prototype)
<!-- [![PyPI](https://img.shields.io/pypi/v/rag-prototype.svg)](https://pypi.org/project/rag-prototype/)
[![Downloads](https://img.shields.io/pypi/dm/rag-prototype.svg)](https://pypi.org/project/rag-prototype/) -->

> Stateful RAG platform with a hexagonal architecture (Ports & Adapters), FastAPI, canonical mutation flows, and offline evaluation gates. It supports four retrieval modes (BM25, dense vector, dual, hybrid) plus swappable LLM connectors (OpenAI, OpenRouter, Ollama).
> Default runtime mode is `sparse` on SQLite. Dense/dual/hybrid add a local FAISS or NumPy vector index. Canonical mutations, rebuilds, and recovery are first-class.

Version **6.0.1** raises the `filelock` minimum to 4.2.12 for the
`dense-st` extra and the lint and security groups (GHSA-386w-3w6q-9c53).
The installed `rag` command provides
`docs`, `index`, `query`, `serve`, and `eval`, plus `status` and `snapshot`.
Update 5.x scripts that call `rag-import-canonical` or `rag-mcp` to use
`rag docs import` and `rag serve mcp`. The [command and tool reference](docs/USAGE.md#canonical-command-and-tool-surface)
also covers mutation receipts and the supported journal format.

---

## Key Features

* **Clean architecture**

  * Hexagonal (Ports & Adapters): domain decoupled from infrastructure.
  * Explicit typing and domain models.
* **Retrieval**

  * Sparse: BM25 (offline).
  * Dual: sparse candidate pool with dense rerank.
  * Dense: local vector index (`faiss`/`numpy`).
  * Hybrid: local dense+BM25 combination.
* **LLMs**

  * OpenAI Chat (via API key).
  * OpenRouter support (as OpenAI-compatible provider and dedicated proxy endpoint).
  * Local Ollama (over HTTP). Current clients are synchronous.
* **Persistence**

  * SQLite via SQLAlchemy for documents/history + on-disk vector index for dense/hybrid.
* **API**

  * FastAPI with validation and OpenAPI at `/docs`.
  * Public probes: `/healthz`, `/readyz`, Ollama health: `/healthz/ollama`.
  * Config: `/api/config`, Templates: `/api/templates`.
  * OpenRouter proxy (OpenAI-compatible): `POST /api/openrouter/generate`.
* **Tests**

  * Unit, integration, and E2E with `pytest`.

---

## Quick start

```bash
git clone https://github.com/Intrinsical-AI/rag-prototype.git
cd rag-prototype

# Recommended: uv-managed local venv + lockfile installs
# Keep uv cache local to the repo for sandboxed/devcontainer setups.
export UV_CACHE_DIR=.uv_cache
uv venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

# Install runtime deps (uses uv.lock); --extra server adds FastAPI/uvicorn
uv sync --frozen --extra server

# config.yaml is required by default. Fresh source clones include the default file;
# this protects archive/copy workflows where only config.example.yaml is present.
test -f config.yaml || cp config.example.yaml config.yaml

# Installed commands can run from another directory by selecting the same YAML explicitly.
# export RAG_CONFIG_PATH=/absolute/path/to/config.yaml

# Before using /api/ask or expecting /readyz to pass, enable one LLM provider in config.yaml:
# - openai_api_key: "..."
# - openrouter_enabled: true + openrouter_api_key: "..."
# - ollama_enabled: true, with Ollama running locally

# (Optional) Dense/Hybrid deps for local split backend (FAISS)
# uv sync --frozen --extra server --extra dense
#
# (Optional) SentenceTransformers embeddings (heavy: torch/transformers)
# uv sync --frozen --extra dense-st

# (Optional) Dev/Test/Lint groups
# uv sync --frozen --group dev --group test --group lint --no-default-groups
```

The runtime requires `anyio>=4.14.2,<5` to keep the HTTPX/OpenAI transport stack
on a patched version. AnyIO 4.14.2 fixes
[TLS hostname verification (CVE-2026-63374)](https://github.com/agronholm/anyio/security/advisories/GHSA-82r6-8w77-94w6)
and [process-worker stderr handling (CVE-2026-64847)](https://github.com/agronholm/anyio/security/advisories/GHSA-5p39-cfhj-2xmp).
Keep this minimum when updating the lockfile.

Initialize sample data and start:

```bash
# Load sample CSV into the configured backend and, if applicable, build/rebuild retrieval state
rag docs bootstrap


# FastAPI server
rag serve http
# UI: http://localhost:8000/
# Health: http://localhost:8000/healthz
# Readiness: http://localhost:8000/readyz
# Ollama health: http://localhost:8000/healthz/ollama
# Docs: http://localhost:8000/docs
```

> `/healthz` confirms the HTTP app is alive. `/readyz` and `/api/ask` require a configured
> LLM provider and may return `503` until `config.yaml` enables OpenAI, OpenRouter, or Ollama.

> `rag serve http` accepts `--workers` (default 1) and `--reload`/`--no-reload`.
> Host and port come from settings: `APP_HOST`, `APP_PORT`, `API_KEY`,
> `OLLAMA_BASE_URL` and `OLLAMA_ENABLED` override their YAML fields. Other fields
> remain controlled by `config.yaml`. Reload requires one worker.

> Alternative startup (without `rag serve http` wrapper):
> `uvicorn local_rag_backend.http.main:app --reload`.

---


## Configuration

Runtime configuration defaults to `config.yaml` in the process working directory.
When `debug: false`, `cors_allow_origins` accepts only explicit origins such as
`https://app.example.com`; a wildcard (`"*"`) is rejected at startup. Leave the
list empty to disable cross-origin access. Debug mode keeps the permissive
wildcard policy for local development.
Set `RAG_CONFIG_PATH=/absolute/path/to/runtime.yaml` when an installed console script, including
`rag serve mcp`, runs outside the checkout. The selected YAML remains the single runtime source of truth,
and relative paths, including omitted path defaults, resolve against that file's directory. An explicit path passed to
`load_settings_from_yaml(...)` takes precedence over the environment variable. The process fails
fast if the selected file is missing or invalid.
Library imports do not load YAML or open a database. Entry points call `get_settings()`;
`AppContainer.from_settings(settings_obj)` owns the SQL runtime, executor, locks, and
provider configuration for that settings instance. Close containers after use.
See [`config.example.yaml`](./config.example.yaml) for the canonical template.

`RAG_PERF_METRICS_OUT` remains a narrow runtime override for `perf_metrics_out_path`; when both
environment variables are set, its relative value is resolved against the selected YAML directory.

All runtime keys are shown in `snake_case` and map 1:1 to the fields in `config.yaml`.


### Local storage and retrieval

SQLite holds canonical documents, history, tombstones, and the runtime version. Sparse retrieval uses BM25 over those documents. Dense/dual/hybrid modes additionally use a local FAISS or NumPy vector index. All document mutations use the durable saga and local mutation journal. The removed `persistence_backend`, `search_backend`, and remote backend keys are rejected by current settings validation.

**Breaking data change:** ingestion now stores each raw chunk exactly as loaded, with lineage in metadata instead of a text header. `/api/docs/ingest` IDs now depend on raw content and chunker version, not the embedding model. Existing corpora contain transformed text and old IDs. To adopt this format, use a **fresh empty data directory and re-ingest all sources**; an incremental ingest or vector-only rebuild will leave duplicates or mixed content. Keep the old directory separately if its history or journal receipts must remain available.

### Index manifest (dense/dual/hybrid only)

When `retrieval_mode=dense|dual|hybrid`, the system writes an `index_manifest.json` next to `index_path`.
It records stable identifiers for the index build (embedding backend/model, dimension, chunker strategy/version).

If you change any of these settings, `/readyz` and `rag status` will report drift and instruct you to rebuild:
`rag index rebuild` (or `POST /api/index/rebuild`).

**Note:**  **fresh-install only** storage contract.
* canonical document IDs are opaque strings (`doc:<uuid7>`)
* SQL documents use `doc_id` as the primary key
* vector `id_map.json` stores `list[str]`
* no runtime migration/fallback for older schemas or id maps

### Retrieval adapter

`LocalSplitSearchRetriever` orchestrates sparse, dense, dual, and hybrid strategies. If `enable_reranker: true`, the retriever is wrapped by `RerankingRetriever`.

This boundary is enforced in `composition/adapters.py` and consumed by `AppContainer`.


---

## Advanced usage

The detailed ingestion, canonical mutation, and evaluation flows are documented in
[`docs/USAGE.md`](./docs/USAGE.md).

Use these entrypoints for the main workflows:

* `rag docs ingest` for file/directory ingestion.
* `rag docs mutate` for canonical writes via `MutationCoordinator`.
* `rag docs import` for scope/snapshot import and sync.
* `rag index rebuild` for explicit repair of dense/dual/hybrid state.
* `rag eval run`, `rag eval batch`, and `rag eval compare` for offline evaluation gates.

See the evaluation section in [`docs/USAGE.md`](./docs/USAGE.md#operabilidad-metricas-evaluacion-y-reranker)
for batch-spec examples and compare-mode usage.

`rag docs import` accepts RepoGPT `kind="code-units"` / schema `"6"`,
chat-exports `kind="chat-units"` / schema `"4"`, and Tr3v0r
`kind="tr3v0r-canonical-rag"` / schema `"2"`. Unknown, conflicting, and obsolete
producer identities are rejected. Top-level `completion` is reserved for Tr3v0r
and requires its explicit kind and schema version. Preserve that producer
envelope when forwarding exports; native document `metadata.completion` remains
arbitrary metadata. Marker-free native canonical imports remain
supported; the former marker-free chat-exports compatibility envelope is removed.
All CLI, HTTP, and MCP imports use the same validator and replacement gate.
Recognized producer exports authorize scope replacement only by declaring
`replace_scope=true` and passing the applicable completeness and failure checks.
CLI/MCP overrides may restrict them to upsert-only, but requesting replacement
when the producer has not authorized it is rejected before any writes.
Marker-free native imports retain their explicit replacement override.

Tr3v0r scope replacement requires `completion.complete=true`, a complete-run
manifest with its canonical SHA256, accounted parser records, artifact identities
and counts, scope/snapshot binding, and a matching document-set digest. Incomplete
exports carry failure evidence and can only upsert. CLI/MCP replacement overrides
cannot bypass this gate. The receipt establishes processing of the declared local
input snapshot; it does not prove historical coverage or authenticity. Chat
replacement is also refused when `stats.error_count` is nonzero, even if the
other failure fields are cleared.

Partial exports (`stats.failed_files > 0` or a nonempty `failures` list) cannot replace
a scope. Use `rag docs import --json export.json --upsert-only`, HTTP
`replace_scope: false`, or the MCP `replace_scope_override: false` option to import
the available documents while preserving absent ones. Overrides are checked before
any writes. RepoGPT needs its own environment: run `uv sync --frozen --group dev`
in its checkout before running the producer-to-RAG E2E; RAG's interpreter is not a fallback.

RepoGPT v6 module documents with blank residual content are validated, then left out
of the index. The producer export must still contain at least one validated
document; a raw `documents: []` payload cannot clear a scope. An export with no
indexable documents is a no-op in upsert-only mode.
A complete export with `replace_scope=true` deletes stale documents in that scope;
an export with failures cannot replace it. Generic canonical imports still require
at least one non-blank document. Recoverable documents above 20,000 characters are
rejected before any mutation.

Explicit deletion is available through `POST /api/docs/mutate` and
`rag docs mutate --json ...`, using `delete_ids` or `delete_external_ids` (at most
2,048 of each per request). These mutations create tombstones, so they are not
equivalent to an empty canonical replacement. Enumerate documents with filtered,
paginated `/api/docs/query` requests (`limit` at most 1,000, plus `offset`); the
frontend's first 100 documents do not represent an entire scope.

Scope cleanup is a journaled mutation. The saga records before-images and compensates SQL and vector state after failure. Rebuild reads canonical SQL and recreates the index. Whole-import batches are not atomic; each mutation has its own recovery record.

The included frontend uses `POST /api/docs/ingest` and `POST /api/docs/query` with
`{"limit": 100, "offset": 0}`; the latter still returns an array of documents.
Use `make type` for type checking and boolean `debug` values in YAML.
Retrievers return `RetrievalResult`; diagnostic backend names are now
`local_bm25`, `local_vector`, and `local_hybrid`. Evaluation uses the single
`retrieve_ranked_items` callback, returning IDs or `(external_id, score)` pairs.
Embeddings consumers use `local_rag_backend.integrations.embeddings`, rather than
the removed composition wrapper.

Offline evaluation uses dataset-scoped workspaces under `<data_dir>/_eval_workspaces/`.
That runtime stays isolated from the main index, but it is no longer purely ephemeral:

* dense eval workspaces reuse the persisted local index when the dataset signature and vector manifest still match
* changing the dense backend, embedding model, or other vector manifest inputs invalidates the cached eval workspace and rebuilds it
* dense rebuilds bound each embedding call by batch size; the current index rebuild still accumulates vectors in memory
* `RAG_PERF_METRICS_OUT=/abs/path.json` can override `perf_metrics_out_path` for benchmark wrappers without editing `config.yaml`

Optional: better file type detection (best-effort) using `python-magic`:

```bash
uv sync --frozen --extra magic
# or: pip install rag-prototype[magic]
```

`rag docs ingest` detection is Unicode-aware (UTF-8 text with non-ASCII characters is accepted) and
handles unreadable files as best-effort skips instead of aborting the full ingestion run.

Optional: Prometheus metrics (`/metrics`) and structured-ish domain metrics:

```bash
uv sync --frozen --extra monitoring
# then set `enable_monitoring: true` in config.yaml
rag serve http
```

Optional: reranker (retrieval quality knob, measurable via `rag eval run`):

```bash
# set these in config.yaml:
# enable_reranker: true
# reranker_candidate_k: 20
```

Optional: MCP server for agent-facing operational workflows:

```bash
uv sync --frozen --extra mcp
rag serve mcp
# or: python -m local_rag_backend.mcp_server
```

Tools:

* `rag_ask`
* `rag_ask_ephemeral`
* `rag_import_canonical`
* `rag_rebuild_index`
* `rag_eval`
* `rag_status`

The official SDK handles stdio framing, lifecycle and negotiation of its supported
protocol versions. The internal runtime client requires MCP `2025-11-25`.
Every tool declares input/output schemas and effect annotations. SDK diagnostics,
including malformed notification diagnostics, omit request bodies and exception values.
Tools sent as notifications never execute. Invalid arguments and unknown tools return
sanitized JSON-RPC `-32602`; known operational refusals return `isError: true` with
matching JSON text and structured content. Application bugs and invalid outputs return
sanitized `-32603`. Incomplete status reports preserve successful diagnostics and mark
the result as an error. The complete serialized tool result, including both text and
structured content, is limited to 256 KiB; oversized results fail explicitly.

One blocking worker runs per process, and cancellation retains its capacity until the
operation finishes. A client timeout does not prove rollback or cancellation of a mutation.
Library and ordinary CLI imports do not load the optional SDK.

`rag_ask` persists QA history and may call a configured LLM; import, index rebuild
and evaluation mutate their owned data. `rag_eval` bounds `k` to 1–100 (default 3).
`rag_status` only reports live-store presence and frozen snapshot readiness/counts;
it does not create a schema, query live SQL, load a model or claim live freshness.

For queries without RAG storage writes, explicitly prepare a new frozen generation:

```bash
RAG_CONFIG_PATH=/absolute/config.yaml rag snapshot /absolute/new-snapshot
# Set ephemeral_snapshot_dir: /absolute/new-snapshot in the consumer configuration.
```

Preparation is a writer command: it reserves a fresh destination, holds the existing
multi-store write lock and one SQL read transaction while exporting documents and
required vector artifacts, refuses unresolved mutations/drift, then seals the bundle
with a manifest last. Existing destinations are refused. Interrupted, unsealed bundles
remain for explicit inspection; use another fresh destination after correcting the cause.
Only the documents table enters a fresh database; history, tombstones, system state,
configuration, deleted pages and credentials are excluded. Members are bounded to
1 GiB each; the seal is bounded to 1 MiB. Sparse and dual need documents; dense and
hybrid also include the index, ID map and native embedding manifest.

`rag_ask_ephemeral` accepts the same question/k/filters as `rag_ask` and adds a
`snapshot_id` to the answer/sources result. It verifies the seal, members, SHA-256,
configuration and vector identity before use, rejects symlinks, unknown files and
SQLite sidecars, and consumes verified SQLite bytes in a query-only memory image.
It never opens live SQL, initializes schema/history/state, acquires storage locks,
writes embedding/performance caches or falls back to live/WAL data. Generation
freshness is exactly the returned snapshot identity; prepare a new generation to refresh.

Configured embedding/LLM calls can incur cost and remote retention. New query clients
have zero provider retries; the runtime authorizes each call through the dedicated
`rag:query:ephemeral` scope and also disables automatic retries. Its command/result
audit remains durable. Existing history-writing `rag_ask` retains its approval and
idempotency requirements. Local SentenceTransformers require a complete installed
absolute model directory plus `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` at
process startup; model provisioning is a separate writer operation. Synthetic mode
remains available for deterministic acceptance without downloads.

Version 5.0.0 intentionally rejects earlier RepoGPT v5/chat v3 producer payloads.
Generic canonical payloads now default to `replace_scope=false` across CLI, HTTP
and MCP. Set `replace_scope=true` explicitly only for verified complete exports.
Recognized producer exports must declare replacement themselves; nonzero failure
evidence still refuses replacement, including an override.



### Run with Docker Compose (including Ollama)

```bash
# Set API_KEY in your environment, then build and start backend + Ollama
docker compose up -d --build

# (Optional) Pull a model into Ollama once the service is up
docker exec -it ollama ollama pull lfm2.5-thinking

# Verify services
curl http://localhost:8000/healthz
curl http://localhost:8000/healthz/ollama
```

Notes:
- Backend publishes `127.0.0.1:8000`; Ollama is available only within the Compose network.
- Compose requires `API_KEY`. The process bind and startup guard share the same settings.
- Ollama is pinned to 0.35.1; enable it with `ollama_enabled: true` in YAML when needed.
- Configure providers via `config.yaml`.
- `docker-compose.yml` mounts `./config.yaml` read-only at `/app/config.yaml` and sets `RAG_CONFIG_PATH`. Edit that file for retrieval mode and provider settings. Compose supplies `API_KEY` and `OLLAMA_BASE_URL=http://ollama:11434`; enable Ollama in YAML when needed.
- For dense/dual/hybrid in Compose, build the backend with extras, for example:

```bash
docker compose build --build-arg RAG_EXTRAS=dense rag-backend
# add dense-st too if you need SentenceTransformers:
# docker compose build --build-arg RAG_EXTRAS=dense,dense-st rag-backend
docker compose up -d
```

> Docker build expectations (CI parity). Recommended local verification: `docker build --target production .`


---

## Project structure

```bash
.
├── data/                      # CSV, SQLite DB, vector index files
├── src/local_rag_backend/
│   ├── core/                  # domain, ports, services, use cases
│   │   ├── domain/            # entities and types
│   │   ├── ports/             # abstract contracts (Protocol-based)
│   │   ├── services/          # domain services (ETL, RAG runtime, reranking)
│   │   └── use_cases/         # application use cases (ingest, query, mutation, …)
│   ├── infrastructure/        # adapters: llms, retrievers, storage, loaders, observability
│   ├── composition/           # DI container, factory, wiring (transport-neutral)
│   ├── integrations/          # stable installed-consumer APIs (PEP 561 typed)
│   ├── http/                  # FastAPI transport adapter (routers, schemas, middleware)
│   ├── cli_commands/          # CLI transport adapters (ingest, mutate, eval, …)
│   ├── scripts/               # internal scripts (sample data ingestion)
│   └── frontend/              # packaged index.html to serve at /
└── tests/                     # unit + integration + e2e
```

### Extension and integration points

* **Installed embeddings consumer**: use the typed [`local_rag_backend.integrations.embeddings`](docs/embedding_integration.md) API; do not import CLI or composition helpers.
* **LLM**: implement `GeneratorPort` (see `infrastructure/llms/*`) and wire it in `composition/factory.py`.
* **Retriever**: implement `RetrieverPort` and wire it through `composition/adapters.py` (`build_retriever_from_settings` / `build_retriever_with_default_embedder_from_settings`).
* **Vector store**: implement `VectorRepoPort` (e.g., an alternative to FAISS).
* **Document store**: implement `DocumentRepoPort` to use a DB other than SQLite.
* **Loader**: implement `LoaderPort` for new sources (PDFs, web, etc.).



## API

* `GET /` → Serves packaged `index.html` or the source tree `src/local_rag_backend/frontend/index.html`.
* `GET /healthz` and `GET /readyz`
* `GET /healthz/ollama`
* `GET /api/config` and `GET /api/templates`
* `POST /api/ask`
  * Body: `{ "question": "str", "k": int (1..10, default 3), "filters": [{"field":"scope|snapshot_id|source_id|metadata.<key>","values":["..."]}] }`
  * Response: `{ "answer": "str", "sources": [ { "document": {"id": "doc:...", "content": "str", "external_id": "str|null", "source_id": "str|null", "metadata": {...}|null}, "score": float(0..1) }, ... ] }`
* `POST /api/ask_eval` (ephemeral per-request RAG config for retrieval/generator evaluation)
* `GET /api/history?limit=1..100&offset>=0`

* Response: list of `{ id, question, answer, created_at, source_ids[] }` where `source_ids` are string document IDs
* FastAPI docs: `GET /docs` and `GET /openapi.json`
* `POST /api/docs/ingest` (ingest texts)
* `POST /api/docs/query` (list/query documents with structured filters and bounded pages)
* `POST /api/docs/import-conversations` (ingest ChatGPT/Gemini export JSON)
* `POST /api/docs/mutate` (canonical unified docs mutation: upserts, delete_ids, delete_external_ids)
* `POST /api/docs/import-canonical` (scope/snapshot import for external producers such as RepoGPT)
* `POST /api/index/rebuild` (idempotent rebuild of retrieval state from the canonical document store; dense/dual/hybrid only)
* `POST /api/openrouter/generate` (enabled only when `openrouter_enabled=true` and `openrouter_api_key`
  are both set)

Notes:

* Retrieval “scores” are normalized to [0,1] in the adapters.
* The service persists each Q/A with the IDs of the retrieved sources (best-effort; retrieval/answer response is not blocked if history persistence fails).
* For `/api/ask`, default provider selection is `ollama` -> `openai` -> `openrouter` depending on active
  configuration. OpenRouter is only considered available when `openrouter_enabled=true` and
  `openrouter_api_key` is set.
* In dense/dual/hybrid mode, write via `/api/docs/mutate`, `/api/docs/import-canonical`, `rag docs mutate`, or `rag docs import` rather than mutating stores independently.
* `MutationCoordinator` uses a durable saga: SQL commit + vector delta (`apply_delta_atomic`) + journaled compensation/recovery.
* Full rebuild is an explicit repair operation only (`/api/index/rebuild` or `rag index rebuild`), not a normal write fallback.
* `/readyz` is stricter than `/healthz`: it returns `503` when no LLM provider is configured, even if the HTTP app and database are otherwise healthy.
* In dense/dual/hybrid mode, `/readyz` returns `503` when it detects missing/corrupt index files or drift between SQLite documents and the vector index.
* For public/proxy deployments, set `api_key` in `config.yaml` and sanitize `X-Forwarded-For` / `Forwarded` at the edge proxy. The UI's optional **API access** field sends this key with all API calls and keeps it only until the page reloads.
* Filter `values` must be a nonempty array of nonblank strings. Values are trimmed; strings, numbers, and blank items are rejected (`422` in HTTP, `-32602` in MCP).
* Document/history reads and readiness I/O run through the container's worker executor. Document pagination does not provide a stable snapshot across separate requests.
* Conversation uploads exceeding 50 MiB return `413` before parsing or mutation.
* The local mutation journal keeps active records in `active/` and terminal receipts in `done/`. Committed receipts omit before-images. Terminal receipts are retained for up to 30 days or 256 MiB, with maintenance under the write lock; exact `op_id` replay is bounded by that retention window. Only schema-v2 records in `active/` or `done/` are accepted. Flat/unversioned layouts and former outcome aliases are refused and preserved; no conversion runs. Incomplete or corrupt records make `/readyz` return `503`; unresolved active records block writes, while a corrupt terminal receipt blocks replay of its `op_id`. Rebuilding the vector index does not repair the journal.

Example:

```bash
curl -X POST "http://localhost:8000/api/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "k": 3, "filters":[{"field":"metadata.unit_type","values":["function"]}]}'
```

---

## Strict Request-Flow Architecture (`/api/ask`)

The following diagram maps the real runtime path of a request from
`src/local_rag_backend/http/routers/rag_router.py` to `core/ports` and into
`infrastructure/retrieval`.

```mermaid
flowchart TD
    C[Client HTTP] --> M[FastAPI app\nhttp/main.py]
    M --> AR[API Router\nhttp/api_router.py]
    AR --> RR[RAG Router\nhttp/routers/rag_router.py::ask]

    RR --> D1[Dependency\nhttp/dependencies.py::get_rag_service]
    D1 --> F1[Factory\ncomposition/factory.py::get_rag_service]
    F1 --> AC[AppContainer\ncomposition/container.py::get_rag_service]
    AC --> BRS[build_rag_service\ncomposition/container.py]

    BRS --> RS[core/services/rag_runtime.py::RagService]

    BRS --> COMP[build_retriever_with_default_embedder_from_settings\ncomposition/adapters.py]
    COMP --> RP[core/ports::RetrieverPort]
    RP --> LSR[infrastructure/search_backends/local_split.py::LocalSplitSearchRetriever]
    LSR --> SBR[infrastructure/retrieval/sparse_bm25.py::SparseBM25Retriever]
    RP --> DFR[infrastructure/retrieval/dense_vector.py::DenseVectorRetriever]
    RP --> HR[infrastructure/retrieval/hybrid.py::HybridRetriever]
    COMP --> RER[core/services/reranking.py::RerankingRetriever]
    RER --> RP

    BRS --> GP[core/ports::GeneratorPort]
    GP --> OAI[infrastructure/llms/openai_chat.py::OpenAIGenerator]
    GP --> OLL[infrastructure/llms/ollama_chat.py::OllamaGenerator]

    BRS --> HP[core/ports::QAHistoryPort]
    HP --> HSQL[infrastructure/persistence/sql/history_storage.py::HistorySqlStorage]

    RR --> RB[infrastructure/concurrency/blocking.py::BlockingExecutor.run_blocking]
    RB --> RS
    RS --> RP
    RS --> GP
    RS --> HP
    RS --> RR
    RR --> RESP[HTTP response\nAskResponse]
```

### Strict sequence (runtime)

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant Router as http/routers/rag_router.py::ask
    participant Dep as http/dependencies.py::get_rag_service
    participant Factory as composition/factory.py::get_rag_service
    participant Container as composition/container.py::AppContainer
    participant RagService as core/services/rag_runtime.py::RagService
    participant Retriever as core/ports::RetrieverPort
    participant InfraRet as infrastructure/retrieval/*
    participant Gen as core/ports::GeneratorPort
    participant Hist as core/ports::QAHistoryPort

    Client->>Router: POST /api/ask {question, k}
    Router->>Dep: resolve RagService dependency
    Dep->>Factory: get_rag_service()
    Factory->>Container: get_rag_service() (cached by version)
    Container-->>Factory: RagService instance
    Factory-->>Dep: RagService
    Dep-->>Router: RagService

    Router->>RagService: container.blocking_executor().run_blocking(service.ask)
    RagService->>Retriever: retrieve(RetrievalRequest)
    Retriever->>InfraRet: configured local or remote strategy
    InfraRet-->>Retriever: RetrievalResult
    Retriever-->>RagService: RetrievalResult

    RagService->>Gen: generate(question, contexts)
    Gen-->>RagService: answer
    RagService->>Hist: save(question, answer, source_ids)
    RagService-->>Router: {answer, docs, scores}
    Router-->>Client: AskResponse
```


---

### Type boundaries

* `http/schemas/*`: HTTP request/response contracts (Pydantic transport layer).
* `core/use_cases/results.py`: use-case outputs shared by API/CLI.
* `core/services/types.py`: transport-agnostic core DTOs (chunking/eval/detection).
* `core/domain/entities.py`: domain entities and business invariants.
* `infrastructure/persistence/*/models.py`: ORM persistence models.

---




## Current limitations

* Synchronous LLM clients (httpx/OpenAI SDK); migration to async is straightforward but not included.
* Minimal UI with browser smoke coverage for add/list/ask, authentication, visibility, and error responses.
* Minimal API-key auth is available via `api_key` in `config.yaml`, but there is no user/role authZ or rate limiting.
* When using the FAISS backend, the index type is `IndexFlatL2` (simple). For large volumes, consider IVF/HNSW or other backends.

## Runtime considerations

* **Runtime ownership**: each `AppContainer` owns its cached `RagService` and runtime resources. HTTP/CLI/MCP use one default context per process; explicit containers can use independent settings. With `uvicorn --workers N`, each worker owns its own runtime.
* **Cross-process coordination files**: multi-store write lock and RAG reload token are stored in a shared coordination directory (`Settings.get_coordination_dir()`), preferring explicit absolute `data_dir`; when `data_dir` is relative/default and `sqlite_url` resolves to an absolute SQLite path, it uses the DB parent directory to keep workers/CLI aligned.
* **Metrics**: if `enable_monitoring: true` and `prometheus-client` is installed, `/metrics` provides Prometheus format.
* **Dense/Hybrid**: must use the same embedding model for indexing and querying (`st_embedding_model`).

## Tests

```bash
make sync
make check
make pre-commit
make smoke-embedding-api-wheel
make build
make smoke-package
make smoke-frontend
```

The installed-package job retains RAG's exact wheel/sdist with source revision/tree,
runtime/configuration/lockfile hashes, installed origins and JUnit receipts. Fresh
`[server,mcp]` installations run the existing synthetic embedding API assertions and
snapshot fixture, and snapshot/status/help CLI entrypoints. The installed CLI also
runs `rag query search` with matching and nonmatching filters against the live sparse
SQLite fixture. Official SDK stdio status and query calls cover sparse, dense, dual
and hybrid snapshots. IPv4/IPv6 and DNS are denied. CLI search and SDK reads deny
file mutations and preserve all fixture hashes. The search CLI makes zero provider
calls. The SDK snapshot query uses a deterministic HTTP stub for the provider. CLI
status runs during the explicit setup writer phase. Public CI keeps the canonical
producer gate separate so private producer wheels stay local.

The frontend smoke reuses the workspace's installed Playwright and Chromium
from Python Lair; set `PLAYWRIGHT_MODULE` to another installed `@playwright/test`
path outside this workspace. It checks opaque document IDs and literal HTML with temporary SQLite data, API-key forwarding and non-JSON failures, and real browser add/list/query plus visibility using
temporary SQLite data and a loopback Ollama response double. It needs permission
to launch Chromium and bind loopback ports; it does not contact an external LLM
service. Temporary evidence is printed under `/tmp`.

The default RepoGPT consumer gate uses `tests/fixtures/repogpt_code_units_v6.json`.
It requires no sibling checkout. Live producer coverage is explicit: set `REPOGPT_ROOT`; the helper uses the
versioned source fixture and passes `--replace-scope --include-tests --repo-key repogpt_eval_repo`.
Invalid configured paths or producer failures fail the test.

> Test suite includes unit, integration, and E2E (FastAPI TestClient). The vector layer defaults to `vector_backend: auto` (FAISS when available, NumPy fallback otherwise), and many tests use stubs/mocks for external providers. The suite enforces `--cov-fail-under=85` via `pyproject.toml`.

### Security checks

`make sec` and `make sec-hard` run Bandit and pip-audit from the selected locked
security environment. The dependency input is a frozen, hashed export of runtime,
server and MCP dependencies. Auditing uses PyPI's advisory service without installing audited
packages or resolving dependencies. It does not audit every optional or hook
environment, and does not establish blanket security clearance.

The dependency backend is pip-audit 2.10.1; Safety's legacy `check` command and
`SAFETY_API_KEY` are no longer used by these targets. Existing stored credentials
are not changed. Output includes a JSON outcome and dependency report; Bandit
locations omit source snippets and possible secret literals.

`make sec-soft` softens only findings backed by complete valid reports. Export,
collection, skipped dependencies, network/tool errors, partial reports and
cleanup failures still fail both modes. This intentionally tightens the former
soft target, which ignored every command failure. Temporary inputs/reports are
removed on every exit; retain command logs when durable evidence is needed.

### CI gates

Current CI gates include:

- `pre-commit run --all-files`
- `ruff check src tests` and `ruff format --check src tests`
- `mypy src`
- architecture guardrails: `pytest -q -o addopts='' tests/architecture/test_*.py`
- `lint-imports` (macro architecture contracts via `.importlinter`)
- tests on Python `3.11` and `3.12` (Ubuntu) plus Windows smoke tests
- strict, locked security gate (`bandit` + `pip-audit` over runtime/server/MCP dependencies)
- Docker build for `--target production` on `main/master`

Workflow trigger note: documentation-only changes run CI because docs describe
executable setup, gate, and operational contracts.
- Run local validation before pushing doc-only changes that alter
  architecture/API/operations guidance.

For local parity, use:

```bash
make lint
make lint-imports
make type
make test
make sec        # strict
make sec-soft   # non-blocking local audit
```

## See also: LangChainLoader
You can ingest data from any LangChain document loader via the `LangChainLoader` adapter, which implements the project's `LoaderPort`.

Installation:

```bash
uv sync --frozen --extra loaders
# or when installing from PyPI:
# pip install rag-prototype[loaders]
```

Quick usage example:

```python
from langchain_community.document_loaders import WebBaseLoader
from local_rag_backend.composition.container import AppContainer
from local_rag_backend.core.use_cases.docs_mutation import (
    MutationCoordinator,
    MutationIntent,
    MutationUpsertInput,
)
from local_rag_backend.infrastructure.ingestion.loaders import LangChainLoader
from local_rag_backend.settings import get_settings

settings = get_settings()

# 1) Wrap any LangChain loader
lc_loader = WebBaseLoader(["https://example.com"])  # or DirectoryLoader, SitemapLoader, etc.
loader = LangChainLoader(lc_loader, drop_empty=True, metadata_filter={"lang": "en"})

# 2) Convert LoaderPort items into a canonical mutation intent
upserts = []
for i, item in enumerate(loader.load()):
    locator = item.lineage.record_locator or f"item:{i}"
    upserts.append(
        MutationUpsertInput(
            external_id=f"{item.lineage.source_uri}#{locator}",
            content=item.text,
            source_id=item.lineage.source_uri,
            metadata=item.metadata,
        )
    )

# 3) Persist through the canonical write path
container = AppContainer.from_settings(settings)
coordinator = MutationCoordinator(settings_obj=settings, ports=container.docs_mutation_ports())
summary = coordinator.execute(
    MutationIntent(op_id="", upserts=tuple(upserts), source="langchain:web")
)
print(summary)
```

Notes:

- `drop_empty=True` skips whitespace-only documents.
- `metadata_filter={...}` yields only items whose metadata includes the given key/value pairs.
- Application writes should go through `MutationCoordinator` so SQLite and vector state stay coordinated.
- The adapter expects each LangChain `Document` to have `page_content` and `metadata` fields. It gracefully falls back to dict-like objects or stringification when needed.

---

## License

MIT. See [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ by [Intrinsical AI](https://python-lair.space) & Co.**

</div>


Architecture checks discover every Python module as part of a regular package.
Core restrictions include transitive imports. Router restrictions forbid direct
concrete adapter imports; wiring through composition is permitted. The AST checks
resolve relative imports as well as absolute imports.
