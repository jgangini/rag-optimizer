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

- `lexical_bm25`
- `dense_local`
- `dense_openai`
- `hybrid_rrf`
- `hybrid_rrf_openai`
- `hybrid_rrf_bge`
- `hybrid_rrf_cohere`
- `agentic_search`
- `agentic_dense`

Los IDs se conservan por compatibilidad histórica. La interfaz presenta nombres orientados al
método, disponibilidad y proveedor, y dibuja con React Flow la topología ejecutada. El chat web habilita el procesamiento externo al enviar la pregunta.

La recomendación se calcula por proyecto a partir de calidad, latencia, coste, privacidad y
estabilidad. No se presenta ninguna estrategia como universalmente superior.

La calibración usa la misma lista ordenada de preguntas y el mismo modelo generador para todas
las estrategias, incluido Agentic RAG. Un juez ciego calcula corrección y completitud y guarda
cada evaluación en SQLite. Recall@10 cuenta los documentos con relevancia positiva recuperados entre los diez primeros respecto al total de relevantes. NDCG@10 pondera el grado de relevancia y la posición.
`RAG_CALIBRATOR_EVAL_MODEL` fija el juez y, si no se define, hereda `OPENAI_MODEL`.

## Laboratorio agéntico

Cada `RUN` prepara una campaña reproducible de optimización. Los parámetros introducidos por
el usuario son la línea base; el backend resuelve automáticamente la profundidad de búsqueda,
el holdout y las validaciones según la muestra, y mantiene la aprobación ligada al hash del
plan. Antes de aprobar, el mismo popup permite describir opcionalmente el caso de uso. Ese
contexto personaliza la recomendación y solo cambia pesos o p95 cuando el usuario acepta una
sugerencia explícita. El asesor propone e interpreta; las métricas, restricciones, Pareto,
bootstrap y sensibilidad se calculan en el backend.

La CLI ofrece paridad mediante `rag-calibrator experiment plan|approve|run|list|status|pause|resume|cancel|export`.
El modelo asesor se elige en Settings entre los IDs devueltos por la credencial; `gpt-5.5` se
preselecciona únicamente cuando aparece en ese catálogo.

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
`.env.example`; de este modo, los indices y rerankings locales pueden regenerarse con los
mismos pesos. La ventana Nomic de 512 tokens también forma parte del manifiesto del índice:
cambiarla exige reconstruirlo y evita comparar artefactos generados con presupuestos distintos.
`RAG_CALIBRATOR_EMBED_REVISION` fija los pesos/configuración de Nomic,
`RAG_CALIBRATOR_EMBED_CODE_REVISION` fija su código remoto confiado y
`RAG_CALIBRATOR_RERANK_REVISION` fija BGE. Son hashes de revisión reproducibles, no secretos.

## Documentación

- [Arquitectura y flujo del chat](docs/architecture.md)
- [Pruebas y entorno de desarrollo](docs/testing.md)
- [Tutorial de comparación](docs/tutorial.md)
- [Despliegue en un servidor privado](docker/unir/README.md)
- [Mapa de módulos y contratos](openwiki/quickstart.md)
