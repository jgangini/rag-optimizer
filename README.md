<p align="center">
  <img src="docs/assets/portada.png" alt="Un cernícalo compara dos fichas de resultados" width="224">
</p>

<h3 align="center">RAG Optimizer</h3>

<p align="center">Compara cómo recuperan información nueve estrategias RAG y elige una para tu corpus según la calidad, la latencia, el coste, la privacidad y la estabilidad.</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Licencia-MIT-165D63?style=flat-square" alt="Licencia MIT"></a>
  <a href="app/backend/pyproject.toml"><img src="https://img.shields.io/badge/Paquete-0.1.0-2346AC?style=flat-square" alt="Paquete 0.1.0"></a>
</p>

<p align="center"><strong>Tecnologías</strong></p>
<p align="center">
  <a href="app/backend/pyproject.toml"><img src="https://img.shields.io/badge/Python-FastAPI-165D63?style=flat-square" alt="Python y FastAPI"></a>
  <a href="app/frontend/package.json"><img src="https://img.shields.io/badge/React-TypeScript-2346AC?style=flat-square" alt="React y TypeScript"></a>
  <a href="docker/compose.yaml"><img src="https://img.shields.io/badge/Docker-Compose-145595?style=flat-square" alt="Docker Compose"></a>
</p>
<p align="center"><a href="#inicio-rápido">Inicio rápido</a> · <a href="docs/tutorial.md">Primera prueba</a> · <a href="docs/architecture.md">Arquitectura</a></p>

## Qué puedes comprobar

Carga un corpus y pregunta por un dato que conozcas. El chat permite contrastar la respuesta con las fuentes recuperadas. Si dispones de preguntas de referencia, puedes medir los tiempos y la calidad de las estrategias sobre la misma muestra. El coste es un indicador relativo de consumo y la privacidad se estima por el volumen de texto enviado a proveedores externos.

Los datos persisten en el equipo que ejecuta el backend. La generación con OpenAI y las estrategias remotas pueden enviar fragmentos a proveedores y generar cargos. En una instalación compartida, los usuarios con acceso también comparten proyectos, conversaciones y configuración.

El contrato canónico es un bundle Parquet v2 (`corpus.parquet`, `queries.parquet`,
`qrels.parquet`, `gold.parquet` y `manifest.json`). JSONL se admite únicamente para migrar
bundles heredados o exportar evidencia de auditoría.

Un ZIP de archivos Markdown también puede importarse como corpus exploratorio. Los originales
se preservan bajo `notes/`, pero el runtime genera filas canónicas y Agentic RAG las consulta a
través de `documents.sqlite` con `list_documents`, `search_documents` y `read_document`. No se
materializan archivos Markdown desde Parquet. El corpus exploratorio permite chat agéntico y se
habilita para calibración al adjuntar `queries.parquet`, `qrels.parquet` y `gold.parquet`.

## Inicio rápido

Desde la raíz del proyecto, con Docker Compose instalado, ejecuta el siguiente comando.

```powershell
docker compose -f docker/compose.yaml up --build
```

Abre [Home](http://127.0.0.1:8080/home) y descarga el ZIP de ejemplo. La primera construcción instala las dependencias de aprendizaje automático. Para consultar documentos, configura OpenAI en Settings. Cohere solo es necesario para su estrategia de reordenación.

El [despliegue privado de UNIR](docker/unir/README.md) añade un formulario web y una sesión de dos horas. Para desarrollar en local, consulta la [guía de pruebas](docs/testing.md). Los datos de la defensa y las credenciales quedan fuera del repositorio.

## Estrategias

En **Home → Comparar Estrategias RAG** puedes recorrer los pasos de cada método. En **Nuevo chat**, elige un proyecto con índices listos, marca una o más estrategias y envía una sola pregunta. Para conocer el origen de cada respuesta, abre **Fuentes consultadas**.

| Estrategia e identificador | Cómo busca | Cuándo probarla |
| --- | --- | --- |
| **BM25** · `lexical_bm25` | Busca palabras en SQLite FTS5. | Conoces una referencia exacta, un código o un nombre. |
| **Dense local** · `dense_local` | Compara vectores de Nomic en el servidor. | El documento usa sinónimos y quieres calcular los vectores localmente. |
| **Dense OpenAI** · `dense_openai` | Busca en el índice local con vectores calculados por OpenAI. | Quieres comparar un segundo modelo semántico con Nomic. |
| **RRF local** · `hybrid_rrf` | Fusiona por posición las listas de BM25 y Nomic. | La pregunta combina un identificador con una descripción. |
| **RRF OpenAI** · `hybrid_rrf_openai` | Fusiona BM25 con Dense OpenAI. | Ya tienes el índice de OpenAI y también importan las coincidencias exactas. |
| **RRF + BGE** · `hybrid_rrf_bge` | Reordena los candidatos de RRF local en el servidor. | Hay documentos muy parecidos y puedes dedicar CPU al segundo ordenamiento. |
| **RRF + Cohere** · `hybrid_rrf_cohere` | Envía candidatos de RRF local a Cohere para reordenarlos. | Quieres contrastar BGE con un proveedor externo y puedes compartir el texto. |
| **Agente SQLite** · `agentic_search` | El agente busca por palabras y lee documentos por tramos. | Debes contrastar versiones o consultar varias fuentes con nombres conocidos. |
| **Agente Dense** · `agentic_dense` | El agente busca con Dense OpenAI y lee en SQLite. | Necesitas explorar el tema aunque desconozcas las palabras originales. |

Todas las opciones del chat usan OpenAI para responder. «Local» describe la recuperación o la reordenación. Las variantes Dense OpenAI, RRF OpenAI y Agente Dense requieren el índice **Dense API**. Para construir ese índice y consultar, OpenAI recibe el texto que debe vectorizar y puede cobrar por el procesamiento. Los vectores se guardan y se buscan en el servidor del proyecto. Consulta la [guía de uso](docs/tutorial.md) para verificar una respuesta.

La recomendación se calcula por proyecto a partir de calidad, latencia, coste, privacidad y
estabilidad. No se presenta ninguna estrategia como universalmente superior.

La calibración usa la misma lista ordenada de preguntas y el mismo modelo generador para todas
las estrategias, incluido Agentic RAG. Un juez ciego calcula corrección y completitud y guarda
cada evaluación en SQLite. Recall@10 cuenta los documentos con relevancia positiva recuperados entre los diez primeros respecto al total de relevantes. NDCG@10 pondera el grado de relevancia y la posición.
El juez elegido en **Settings** tiene prioridad. Si falta, se usa `RAG_CALIBRATOR_EVAL_MODEL` y, en último lugar, el generador configurado.

## Laboratorio agéntico

1. En **Settings → Agent**, selecciona el asesor, el generador y el juez entre los modelos disponibles.
2. En **RAG Optimizer**, elige el corpus, la muestra y las estrategias. Los parámetros iniciales forman la línea base. Los cinco pesos deben sumar el 100 %.
3. Pulsa **RUN** para revisar el alcance. Puedes describir el caso de uso y aceptar o descartar los cambios de pesos y latencia que proponga el asesor.
4. **Aceptar** puede iniciar la ejecución. El servidor valida el plan, mide las configuraciones y guarda el informe. Comprueba los fallos y el tamaño de la muestra antes de elegir.

### Consultar una campaña desde la terminal

Desde la raíz del proyecto, usa el contenedor del inicio rápido para consultar las campañas guardadas en su volumen. Sustituye `ID_DE_EJECUCION` por un identificador de la lista.

```bash
docker compose -f docker/compose.yaml exec backend rag-calibrator experiment list
docker compose -f docker/compose.yaml exec backend rag-calibrator experiment status --run ID_DE_EJECUCION
```

Si trabajas en el [entorno de desarrollo](docs/testing.md), ejecuta `uv run --no-sync rag-calibrator experiment list` desde `app/backend`. Por defecto, ese entorno consulta otro almacén. Usa `experiment --help` para ver las opciones de planificación, aprobación, pausa, reanudación y exportación.

### Informes de referencia

En `/home#agentic-analytics`, los informes ordinarios permiten revisar el mejor candidato de cada estrategia. Los informes de referencia con etiqueta y pesos guardados también incluyen el comparador interactivo.
El comparador y la tabla comparten la clasificación. Se puede elegir la categoría desde
cualquiera de las dos vistas. Al cambiar de informe se vuelve a «Por criterio» y «Calidad».

- **Por criterio** usa solo la métrica elegida. Gana la mayor calidad agregada o estabilidad,
  o el menor valor de latencia p95, coste proxy o caracteres enviados a terceros. La columna
  Score conserva la puntuación publicada de 0 a 1.
- **Multicriterio** comienza con los pesos y las puntuaciones originales sobre 100.
  Al elegir un perfil, los porcentajes muestran los pesos activos. Por ejemplo, Latencia
  asigna el 55 % a p95, el 25 % a calidad, el 10 % a coste y el 5 % a cada criterio restante.
  Si se ajustan los pesos manualmente, la clasificación se pausa hasta que sumen 100 %.
  «Original» recupera la puntuación guardada.

Los empates comparten puesto. La columna ordenada aparece en azul y los mejores valores
en verde. Pulsar un encabezado cambia el orden de lectura sin reasignar puestos.
La selección del radar solo afecta a las líneas visibles. Las barras, las exportaciones
y el desglose por tipo de pregunta conservan los resultados originales.

La puntuación usa la calidad de los componentes agregados, el p95 interpolado, el coste
relativo (incluida la llamada a Cohere), la exposición y la estabilidad. Cuando se muestra la calidad media, esta promedia las calidades de las preguntas individuales.

La puntuación por tipo de pregunta es relativa a ese subconjunto. Un caso individual solo
describe la pregunta observada. «Ver motivo» desglosa los fallos por estrategia cuando se dispone de ese detalle.
El importador opcional de informes archivados requiere evidencia externa que no se distribuye con el código.

## Credenciales

Las claves se pueden inicializar con `OPENAI_API_KEY` y `COHERE_API_KEY` en el entorno o en
el archivo local `.env`, que está excluido de Git. En Docker local también se pueden guardar
desde `/settings`: el backend las conserva en el volumen `calibrator-state`, con permisos
restrictivos, y solo devuelve valores enmascarados. Nunca deben copiarse a capturas, logs ni
artefactos experimentales.

El modelo predeterminado `gpt-5.4-nano` mantiene bajo el coste de las pruebas RAG. La interfaz
no expone `temperature` para conservar una configuración reproducible; si se cambia
`OPENAI_MODEL`, primero debe validarse esa capacidad antes de incorporarla a la configuración
experimental.

Los modelos Nomic y BGE se descargan en `data/models/` y sus revisiones se fijan en
`.env.example`; de este modo, los índices y rerankings locales pueden regenerarse con los
mismos pesos. La ventana Nomic de 512 tokens también forma parte del manifiesto del índice:
cambiarla exige reconstruirlo y evita comparar artefactos generados con presupuestos distintos.
`RAG_CALIBRATOR_EMBED_REVISION` fija los pesos/configuración de Nomic,
`RAG_CALIBRATOR_EMBED_CODE_REVISION` fija su código remoto confiado y
`RAG_CALIBRATOR_RERANK_REVISION` fija BGE. Son hashes de revisión reproducibles, no secretos.

## Documentación

- [Arquitectura del sistema y flujos de datos](docs/architecture.md)
- [Pruebas y entorno de desarrollo](docs/testing.md)
- [Tutorial de comparación](docs/tutorial.md)
- [Despliegue en un servidor privado](docker/unir/README.md)
- [Mapa de módulos y contratos](openwiki/quickstart.md)
