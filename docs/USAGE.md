# RAG Stateful: mutación canónica y evaluación

Este documento describe el uso avanzado de `rag-prototype` como librería de Python para construir flujos de trabajo de RAG (Retrieval-Augmented Generation) personalizados. El quick start vive en `README.md`; aquí se documentan la configuración, la ingesta canónica, la consulta y la evaluación.

## Por qué existe esta complejidad

Este proyecto no está optimizado para "subir documentos y preguntar". Está diseñado como una plataforma RAG stateful donde el estado canónico, la proyección de búsqueda y la evaluación viven separados por contrato.

Por eso existen tres piezas que no conviene saltarse:

* `MutationCoordinator`: garantiza que toda mutación pase por el write-path canónico con saga durable.
* `rag index rebuild` / `POST /api/index/rebuild`: el índice de lectura es reparable y derivado; el rebuild explícito evita que el estado corrupto se oculte como si fuera normal.
* `rag eval run` y `rag eval compare`: cualquier cambio de chunking, retrieval o reranking debe pasar por un gate reproducible para evitar regresiones silenciosas.

Si tu caso de uso no necesita este nivel de control, probablemente te baste una topología más simple. Si sí lo necesitas, esta complejidad es intencional.

## Requisitos Previos

1.  **Proveedor LLM habilitado**: Configura `openai_api_key`, `openrouter_enabled` + `openrouter_api_key` o `ollama_enabled: true` en `config.yaml`, y verifica que el proveedor elegido esté operativo.
2.  **Entorno listo**: Este documento asume que el proyecto ya está instalado y configurado. Los pasos de instalación viven en el `README.md`.

---

## Paso 1: Configuración del Entorno

La librería se configura mediante un único archivo YAML. Por defecto se carga `config.yaml` desde
el directorio de trabajo; un comando instalado puede ejecutarse desde otra ubicación definiendo
`RAG_CONFIG_PATH=/ruta/absoluta/runtime.yaml`.
Las rutas se resuelven relativas a ese archivo, no al directorio actual.
Toma como base `config.example.yaml` y copia el archivo a `config.yaml` antes de editarlo.
El YAML seleccionado sigue siendo la única fuente de configuración: `RAG_CONFIG_PATH` elige el
archivo, no reemplaza campos individuales. `RAG_PERF_METRICS_OUT` conserva su excepción limitada
para `perf_metrics_out_path`. Si despliegas con Compose, monta el YAML y apunta
`RAG_CONFIG_PATH` a su ruta dentro del contenedor.

```yaml
# config.yaml
app_host: 127.0.0.1
app_port: 8000
debug: false
log_level: INFO
enable_monitoring: false
enable_reranker: false

api_key: null
public_bind_requires_api_key: true
cors_allow_origins: []

retrieval_mode: sparse
vector_backend: auto
hybrid_retrieval_alpha: 0.5
dual_candidate_k: 50
st_embedding_model: all-MiniLM-L6-v2

openai_api_key: null
openrouter_enabled: false
openrouter_api_key: null
ollama_enabled: false
ollama_model: lfm2.5-thinking
sqlite_url: sqlite:///./data/custom_app.db
data_dir: data
faq_csv: data/faq.csv
eval_dataset_path: datasets/rag_eval_v1.jsonl
```

En producción (`debug: false`), `cors_allow_origins` debe quedar vacío o enumerar
orígenes exactos, por ejemplo `["https://app.example.com"]`. El comodín `"*"`
se rechaza al arrancar; solo se habilita automáticamente en modo debug local.

La persistencia y la búsqueda son locales: SQLite y, para `dense`, `dual` o `hybrid`, un índice FAISS/NumPy. Los selectores antiguos de backends remotos ya no son válidos.

**Cambio de formato:** ahora se guarda el chunk original; el linaje queda en metadata. Los IDs de `/api/docs/ingest` dependen del texto original y de la versión de chunking. Para pasar de datos anteriores, usa un directorio de datos vacío y vuelve a ingerir todas las fuentes. La ingesta incremental y un rebuild solo del índice dejan contenido mixto o duplicados.

## Paso 2: Implementación de un `Loader` Personalizado

La librería define una interfaz (`port`) para los cargadores de datos. Para crear uno custom, solo es necesario implementar la clase `LoaderPort`.


```python
# my_custom_loader.py

from typing import Iterable, Any

from local_rag_backend.core.domain.entities import LoadedItem
from local_rag_backend.core.domain.types import ItemLineage
from local_rag_backend.core.ports import LoaderPort

class DictListLoader(LoaderPort):
    """Un cargador personalizado que lee datos de una lista de diccionarios."""

    def __init__(self, data: list[dict[str, Any]]):
        self._data = data

    def load(self) -> Iterable[LoadedItem]:
        """Genera LoadedItems a partir de la lista de datos."""
        for i, item in enumerate(self._data):
            # Asume que cada diccionario tiene 'title' y 'content'
            text = f"{item.get('title', '')}\n\n{item.get('content', '')}"
            metadata = {"source": f"dict_item_{i}", **item.get('metadata', {})}
            yield LoadedItem(
                text=text.strip(),
                lineage=ItemLineage(
                    source_uri=f"dict://item/{i}",
                    loader_name="DictListLoader",
                ),
                metadata=metadata,
            )

```

## Paso 3: Ingesta canónica con `AppContainer` + `MutationCoordinator`

Para persistir datos usa siempre el write-path canónico. El script siguiente convierte los items del `Loader` en `MutationIntent` y delega en `MutationCoordinator`; no abre SQLite ni escribe a mano en repositorios concretos.

```python
# run_ingestion.py

from local_rag_backend.composition.container import AppContainer
from local_rag_backend.composition.adapters import build_dense_embedder_from_settings
from local_rag_backend.core.use_cases.docs_mutation import (
    MutationCoordinator,
    MutationIntent,
    MutationUpsertInput,
)
from local_rag_backend.settings import get_settings

settings = get_settings()

# 1. Importar Loader (custom)
from my_custom_loader import DictListLoader

# 2. Datos de ejemplo
my_data = [
    {"title": "Inteligencia Artificial", "content": "La IA es la simulación de procesos de inteligencia humana.", "metadata": {"category": "Tech"}},
    {"title": "Hexagonal Architecture", "content": "Es un patrón de diseño de software que desacopla el núcleo de la aplicación.", "metadata": {"category": "Software"}}
]

def main():
    print("--- Iniciando ingesta canónica ---")

    # 3. Instanciar el contenedor y el coordinador canónico
    container = AppContainer.from_settings(settings)
    container.initialize()
    coordinator = MutationCoordinator(
        settings_obj=settings,
        ports=container.docs_mutation_ports(
            build_embedder=lambda: build_dense_embedder_from_settings(settings_obj=settings),
        ),
    )
    custom_loader = DictListLoader(data=my_data)

    # 4. Convertir cada LoadedItem a MutationUpsertInput
    upserts: list[MutationUpsertInput] = []
    for i, item in enumerate(custom_loader.load()):
        upserts.append(
            MutationUpsertInput(
                external_id=f"dict_item_{i}",
                content=item.text,
                source_id=item.lineage.source_uri,
                metadata=item.metadata,
            )
        )

    # 5. Ejecutar la mutación canónica
    summary = coordinator.execute(
        MutationIntent(
            op_id="script-op-1",
            upserts=tuple(upserts),
            source="script:custom_loader",
        )
    )
    print(f"\n[OK] Ingesta completada: {summary}")

if __name__ == "__main__":
    main()

```

Ejecuta el script para poblar tu backend canónico:

```bash
uv run python run_ingestion.py
```

Nota: el ejemplo evita escrituras directas a SQLite. El mismo flujo funciona en `sparse`, `dense` y `hybrid`; el coordinador decide la estrategia adecuada según la configuración.

## Paso 4: Script de Consulta con un proveedor LLM

Script para hacer preguntas a los datos utilizando `RagService` y el proveedor LLM configurado.

```python
# run_query.py

from local_rag_backend.composition.container import AppContainer
from local_rag_backend.settings import get_settings

def main():
    print("--- Iniciando servicio RAG para consulta ---")

    container = AppContainer.from_settings(get_settings())
    container.initialize()
    rag_service = container.build_rag_service()

    question = "¿Qué es la arquitectura hexagonal?"
    print(f"\nPregunta: {question}")

    # Realizar la consulta
    response = rag_service.ask(question)

    print(f"\nRespuesta del LLM:\n{response['answer']}")

    print("\n--- Fuentes utilizadas ---")
    for doc, score in zip(response["docs"], response["scores"], strict=False):
        print(f"- ID: {doc.id}, Score: {score:.3f}, Contenido: {doc.content[:100]}...")

if __name__ == "__main__":
    main()

```

Ejecuta este script para obtener una respuesta:

```bash
uv run python run_query.py
```

> Siguiendo estos pasos, puedes adaptar este proyecto para construir un sistema RAG con el proveedor LLM que te convenga (OpenAI, OpenRouter u Ollama).

---

## CLI: ingesta desde ficheros/directorios (txt/md/csv)

Para un flujo rápido sin escribir código, puedes ingestar desde rutas locales:

```bash
# Ingesta desde un fichero o un directorio (recursivo por defecto)
rag docs ingest ./docs ./notas.md ./data/faq.csv

# Ver qué se procesaría sin escribir en SQLite/índice vectorial
rag docs ingest --dry-run ./docs
```

Notas:

* En `dense`/`dual`/`hybrid`, la CLI actualiza SQLite y el índice vectorial local (FAISS o NumPy, según `vector_backend`) y borra chunks obsoletos si un fichero se acorta.
* La extensión conocida determina el formato después de descartar contenido binario; para extensiones desconocidas se aplican heurísticas. Opcionalmente puedes instalar `python-magic` con el extra `magic`.
* Si no quieres seguir enlaces simbólicos (incluyendo rutas raíz que sean symlink), usa `--no-follow-symlinks`.

---

## Mantenimiento (dense/dual/hybrid): mutación canónica + repair explícito

`MutationCoordinator` es el write-path canónico: `DURABLE_SAGA` con journal duradero, SQLite como store canónico y vector index local como estado derivado. El journal guarda operaciones activas en `active/` y recibos terminales en `done/`. Los recibos `done/` se retienen hasta 30 días o 256 MiB; por tanto, el replay exacto por `op_id` está limitado a esa ventana. La excepción son los recibos que prevalecen sobre un registro plano incompleto: se conservan hasta resolverlo. Los registros planos antiguos quedan de solo lectura y son replayables. Los registros incompletos o corruptos hacen que `/readyz` devuelva `503`; los activos sin resolver bloquean nuevas escrituras y un recibo terminal corrupto bloquea el replay de su `op_id`.

### 1) CLI (canónico)

```bash
# Upsert (idempotente por op_id)
cat > /tmp/mutate_upsert.json <<'JSON'
{"op_id":"op-upsert-1","upserts":[{"external_id":"doc-1","content":"hola"}]}
JSON
rag docs mutate --json /tmp/mutate_upsert.json

# Delete por IDs SQL
cat > /tmp/mutate_delete_ids.json <<'JSON'
{"op_id":"op-del-ids-1","delete_ids":["doc:...","doc:..."]}
JSON
rag docs mutate --json /tmp/mutate_delete_ids.json

# Delete por external_id (crea tombstones)
cat > /tmp/mutate_delete_ext.json <<'JSON'
{"op_id":"op-del-ext-1","delete_external_ids":["chunk:<sha256>","file:/abs/path:part=file:chunk=0"]}
JSON
rag docs mutate --json /tmp/mutate_delete_ext.json

# Import/sync canónico para productores externos (p.ej. RepoGPT)
cat > /tmp/canonical_import.json <<'JSON'
{
  "scope":"repogpt:demo",
  "snapshot_id":"snap-1",
  "replace_scope": true,
  "documents":[
    {
      "external_id":"repogpt:demo:1",
      "source_id":"repogpt:demo:file:src/app.py",
      "content":"def hello():\n    return 1\n",
      "metadata":{"path":"src/app.py","unit_type":"function"}
    }
  ]
}
JSON
rag docs import --json /tmp/canonical_import.json

# Repair explícito del estado de retrieval
rag index rebuild
```

### 2) API (FastAPI)

Levanta el servidor antes de llamar a la API:

```bash
rag serve http
```

Probes operacionales (públicas):

```bash
curl -s http://localhost:8000/healthz
curl -s http://localhost:8000/readyz
```

`/healthz` solo valida disponibilidad básica del servicio. `/readyz` es más estricto y puede devolver
`503` si no hay proveedor LLM configurado (`openai_api_key`, `ollama_enabled: true`, u OpenRouter con
`openrouter_enabled: true` + `openrouter_api_key`), aunque la app y SQLite estén sanos.

```bash
curl -X POST "http://localhost:8000/api/docs/mutate" \
  -H "Content-Type: application/json" \
  -d '{"op_id":"op-1","upserts":[{"external_id":"doc-1","content":"hola"}]}'

curl -X POST "http://localhost:8000/api/docs/mutate" \
  -H "Content-Type: application/json" \
  -d '{"op_id":"op-2","delete_external_ids":["chunk:<sha256>"]}'

curl -X POST "http://localhost:8000/api/docs/import-canonical" \
  -H "Content-Type: application/json" \
  -d '{"scope":"repogpt:demo","snapshot_id":"snap-1","replace_scope":true,"documents":[{"external_id":"repogpt:demo:1","source_id":"repogpt:demo:file:src/app.py","content":"def hello():\n    return 1\n","metadata":{"path":"src/app.py","unit_type":"function"}}]}'

curl -X POST "http://localhost:8000/api/docs/query" \
  -H "Content-Type: application/json" \
  -d '{"limit":50,"offset":0,"filters":[{"field":"scope","values":["repogpt:demo"]},{"field":"metadata.unit_type","values":["function"]}]}'

curl -X POST "http://localhost:8000/api/index/rebuild"
```

Si has configurado `api_key` en `config.yaml`, añade `-H "X-API-Key: <api_key>"`. Además, por defecto las peticiones no-locales requieren API key.

### 3) Como librería (flujo programático recomendado)

```python
from local_rag_backend.core.use_cases.docs_mutation import (
    MutationCoordinator,
    MutationIntent,
    MutationUpsertInput,
)
from local_rag_backend.composition.adapters import build_dense_embedder_from_settings
from local_rag_backend.composition.container import AppContainer
from local_rag_backend.settings import get_settings

settings = get_settings()

container = AppContainer.from_settings(settings)
ports = container.docs_mutation_ports(
    build_embedder=lambda: build_dense_embedder_from_settings(settings_obj=settings),
)
coordinator = MutationCoordinator(settings_obj=settings, ports=ports)

summary = coordinator.execute(
    MutationIntent(
        op_id="script-op-1",
        upserts=(MutationUpsertInput(external_id="doc-1", content="hola"),),
        delete_external_ids=("chunk:<sha256>",),
        source="script:custom",
    )
)
print(summary)
```

Notas:

* El rebuild recompone el índice vectorial local desde SQLite.
* El rebuild completo queda para reparación explícita (`rag index rebuild` / `POST /api/index/rebuild`), no como fallback normal de mutación.
* `rag docs import` / `POST /api/docs/import-canonical` hacen sync por `scope + snapshot_id`; con `replace_scope=true` eliminan documentos obsoletos sin crear tombstones. Si omites `replace_scope`, CLI, HTTP y MCP usan `false`; reemplazar exige una elección explícita y evidencia completa.
* CLI, HTTP y MCP comparten la misma validación tipada para canonical import: RepoGPT code-units v6, chat-exports chat-units v4 y Tr3v0r canonical-rag v2. Los marcadores desconocidos o incompatibles se rechazan. Los productores identificados deben declarar `replace_scope=true` y superar las comprobaciones de completitud y errores para reemplazar un scope. CLI/MCP permiten restringir el modo a upsert-only, pero rechazan un override de reemplazo no autorizado. Las importaciones genéricas conservan su override explícito. Tr3v0r sigue requiriendo evidencia verificable de ejecución completa; las exportaciones incompletas solo permiten upsert.
* Los filtros públicos soportados son sólo `scope`, `snapshot_id`, `source_id` y `metadata.<key>`.
* `rag_status` informa de la presencia del almacén vivo sin consultarlo y de la disponibilidad, identidad y conteo del snapshot congelado. No inicializa esquema ni declara frescura del almacén vivo. `rag_ask_ephemeral` consulta exclusivamente `ephemeral_snapshot_dir`, sin historia/cachés/escrituras RAG y sin reintentos; `rag snapshot DESTINATION` prepara explícitamente un destino nuevo. Consulta los requisitos y límites en la sección MCP del README.

### RepoGPT contract

`RepoGPT code-units v6` es el contrato soportado para la integración canónica de código:

* `kind = "code-units"`
* `schema_version = "6"`
* `scope`, `snapshot_id`, `replace_scope`
* `documents[]` con `external_id`, `content`, `metadata`

El import canónico sigue siendo genérico. El borde valida todos los documentos v6 y omite los módulos estructurales sin contenido residual. Si no queda contenido indexable, `replace_scope=false` no muta datos; una exportación completa con `replace_scope=true` elimina los documentos obsoletos del scope. Las importaciones genéricas vacías siguen siendo inválidas.

---

## Operabilidad: métricas, evaluación y reranker

Monitoring mínimo (Prometheus):
Si activas `enable_monitoring: true` en `config.yaml`, `rag serve http` expone `/metrics` cuando la
dependencia opcional está instalada.

Si tienes `api_key` en `config.yaml`, añade `-H "X-API-Key: <api_key>"` al `curl`.

Evaluación offline reproducible (gate):

```bash
rag eval run --retrieval-mode sparse
rag eval run --retrieval-mode dense --candidate-k 20
rag eval run --retrieval-mode dual --dual-candidate-k 50
rag eval run --retrieval-mode hybrid --hybrid-alpha 0.5
rag eval run --retrieval-mode sparse --run-out /tmp/run.jsonl --report-out /tmp/report.json
rag eval compare --spec /tmp/rag-eval-compare-spec.json
rag eval batch --specs /tmp/rag-eval-batch-specs.json
```

Dataset por defecto: `datasets/rag_eval_v1.jsonl` (o `eval_dataset_path` en `config.yaml`).
El comando reporta métricas estándar de IR a `@k` (`nDCG`, `MAP`, `MRR`, `P`, `Recall`).
El evaluador conserva los scores del retriever cuando están disponibles. Los IDs recuperados
fuera del corpus ya no se filtran silenciosamente: cuentan como no relevantes y aparecen como
anomalías en `--report-out` / `--anomalies-out`.
La evaluación usa un runtime local aislado bajo `<data_dir>/_eval_workspaces/`; no reutiliza ni muta el índice principal.
Ese runtime sí puede reutilizar un índice denso de evaluación ya persistido cuando coinciden:

* la firma del dataset (`dataset_id` + documentos)
* el conjunto de `doc_ids` cargados en el workspace
* el backend vectorial y el manifest esperado del índice

Si cambias el modelo de embeddings, el backend vectorial o cualquier input del manifest denso, la evaluación invalida ese workspace y reconstruye el índice aislado.
El rebuild denso se hace en batches acotados para reducir picos de memoria en corpora grandes, pero sigue siendo un rebuild completo del workspace de evaluación cuando hay drift.
El dataset se valida de forma estricta: IDs duplicados, relevantes vacíos o relevantes fuera del corpus fallan al cargar.
El schema v1 (`relevant_external_ids`) se mantiene. El schema v2 añade qrels graduados:

```json
{"type":"query","query":"alpha","qrels":[{"external_id":"doc:1","relevance":3}]}
```

Los overrides de modo son explícitos:
- `--candidate-k` sólo para `dense`
- `--dual-candidate-k` sólo para `dual`
- `--hybrid-alpha` sólo para `hybrid`

Override útil para wrappers/benchmarks:

```bash
RAG_PERF_METRICS_OUT=/tmp/rag-perf.json rag eval run --retrieval-mode dense
```

Ese env var sobrescribe `perf_metrics_out_path` en tiempo de carga de settings sin editar `config.yaml`.

Comparación baseline-vs-candidate (“Detector de Placebo RAG”):

```bash
cat > /tmp/rag-eval-compare-spec.json <<'JSON'
{
  "k": 3,
  "baseline": {"retrieval_mode": "sparse"},
  "candidate": {"retrieval_mode": "dual", "dual_candidate_k": 50},
  "thresholds": {
    "min_delta_ndcg": 0.02,
    "min_delta_map": 0.02,
    "min_delta_mrr": 0.02,
    "max_regression_precision": 0.01,
    "max_regression_recall": 0.01
  }
}
JSON

rag eval compare \
  --spec /tmp/rag-eval-compare-spec.json \
  --json-out /tmp/rag-eval-compare.json \
  --report-out /tmp/rag-eval-compare-report.json
```

Comportamiento:
- `baseline` y `candidate` se declaran en `--spec`
- `thresholds` contiene los umbrales del gate; si se omite un valor, su default es `0.0`
- exit code `0`: pasa el gate
- exit code `1`: la candidate no mejora lo suficiente o degrada métricas críticas
- exit code `2`: error de configuración, dependencia o entorno

El JSON de salida incluye:
- `baseline`
- `candidate`
- `delta`

El report detallado añade métricas por query y contadores de anomalías, pensado para auditoría,
pooling y futuros adapters RAGAS/BEIR/MTEB/LLM judge.

Smoke e2e reproducible:

```bash
bash scripts/test_rag_eval_compare_e2e.sh
```

Reranker opcional (mejora de calidad medible con `rag eval run`):

```bash
# set these in config.yaml:
# enable_reranker: true
# reranker_candidate_k: 20
```

### Optional external E2E fixtures

El gate RepoGPT por defecto usa la fixture canónica versionada
`tests/fixtures/repogpt_code_units_v6.json`: valida al consumidor RAG sin abrir ni
modificar otro checkout. Para ejecutar el productor real, configura explícitamente
`REPOGPT_ROOT`; se usan su intérprete preparado, el código fuente versionado en
`tests/fixtures/repogpt_eval_repo` y las flags
`export --projection code-units --replace-scope --include-tests --repo-key repogpt_eval_repo`. Los errores configurados fallan,
no se convierten en skips.

La integración opcional del vulnerability pilot usa `VULN_PILOT_PREPARED` y
`VULNS_INGEST_SCRIPT`; sin esas entradas se omite. Una ruta configurada vacía o
inexistente produce un error explícito.


## Canonical command and tool surface

Install the optional `server` and `mcp` extras for the corresponding transports.
Every installed operation uses one command:

| Family | Operations |
|---|---|
| Documents | `rag docs bootstrap`, `rag docs ingest PATH...`, `rag docs import --json FILE`, `rag docs mutate --json FILE` |
| Retrieval | `rag query search QUESTION -k 3 --filters-json '[]'`, `rag query ask QUESTION -k 3` |
| Index | `rag index rebuild` |
| Transport | `rag serve http`, `rag serve mcp` |
| Evaluation | `rag eval run`, `rag eval batch`, `rag eval compare` |
| Inspection/export | `rag status`, `rag snapshot OUTPUT_DIRECTORY` |

There are no `rag-*` console aliases or former top-level command spellings.
The native MCP catalog additionally exposes `rag_search`, `rag_mutate_docs`,
`rag_embedding_status`, and `rag_embed_texts`. Existing native ask, ephemeral ask,
canonical import, index rebuild, evaluation and status capabilities remain.

`rag_search(question, k=3, filters=[])`, `rag query search`, and `POST /api/search`
share the live search operation. It returns `sources` (document plus score),
`retrieval_mode`, and `backend`. Search reads an existing SQLite document store
and, for dense modes, an existing manifest-selected vector generation. Missing
stores, missing indexes or pending mutation recovery cause a refusal; search
never creates them. It constructs no generator and saves no QA history. Sparse
search uses no embedding provider. Dense, dual and hybrid searches retain the
configured query embedder, so provider network access and cost can occur; the
query embedding cache is disabled on this read path. Filters and configured
reranking retain their current semantics.
The CLI allows `-k` from 1 to 100. The HTTP and MCP interfaces accept `k`
from 1 to 10.

`rag_mutate_docs(payload)` requires an explicit, nonblank `payload.op_id`.
The common payload supports `upserts`, `delete_ids`, `delete_external_ids`, and
`hard_delete_external_ids`; its returned summary is the coordinator's durable
receipt. Repeating the same operation identity and intent returns the original
outcome while the receipt is retained. Conflicting intent under the same identity
is refused. HTTP and CLI use the same decoder/coordinator but may generate an
operation identity when omitted.

Embedding tools use the typed embedding integration, its configured model and
limits. Status may initialize provider state; embedding may call a provider and
write its cache. Both advertise those effects. `rag_embed_texts` optionally L2
normalizes results and rejects a requested model that differs from configuration.

Only schema-v2 journal records in `active/` and `done/` are supported. Unsupported
flat/unversioned records and former outcome aliases are preserved and refused.
No data conversion, alias dispatch or migration is provided.
