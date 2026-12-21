# Arquitectura de RAG Optimizer

El chat y la calibración usan el mismo corpus. En el chat se inspecciona una respuesta y sus fuentes. En una campaña se repiten preguntas de referencia para elegir una configuración y comprobar cómo cambia la decisión al variar las prioridades.

[![El portal entra por el control de sesión. FastAPI importa el corpus y coordina el chat y la calibración. Ambos consultan los índices y guardan resultados en SQLite. El comparador utiliza las mediciones de la campaña.](assets/arquitectura.png)](assets/arquitectura.svg)

[Ampliar la figura vectorial](assets/arquitectura.svg) · [Ver las nueve estrategias](../README.md#estrategias) · [Probar el flujo](tutorial.md)

## Del ZIP a una pregunta

1. **Acceso.** El [cliente React](../app/frontend/src/api.ts) consume la [API](../app/backend/src/rag_calibrator/api.py). El Compose local usa Nginx. En el [portal privado](../docker/unir/README.md), el [servidor web](../docker/unir/server.mjs) comprueba la sesión y el origen de las escrituras. Sin sesión devuelve 401 a la API y envía las páginas al formulario. La sesión dura dos horas. Los participantes comparten proyectos, historial, claves configuradas y consumo.
2. **Ingesta.** El servidor valida el ZIP. Un benchmark contiene documentos, preguntas, juicios de relevancia y respuestas de referencia en Parquet. Un ZIP Markdown permite empezar por el chat. Para medirlo hay que adjuntar el conjunto de evaluación.
3. **Índices.** Los [servicios del proyecto](../app/backend/src/rag_calibrator/services.py) preparan SQLite FTS5 y el índice vectorial local con Nomic. El índice de OpenAI se construye por separado. Las dos búsquedas densas recuperan el texto canónico por identificador.
4. **Respuesta.** Cada estrategia seleccionada genera una ejecución. El cliente recibe el avance por estrategia. El [almacén SQLite](../app/backend/src/rag_calibrator/storage.py) conserva las conversaciones, las ejecuciones y las métricas para volver a abrirlas.

## Qué cambia entre las nueve estrategias

| Familia | Recorrido de la pregunta | Recursos |
| --- | --- | --- |
| Léxica (1) | BM25 ordena coincidencias por términos. | SQLite FTS5 |
| Semántica (2) | La pregunta se vectoriza y se compara con documentos del mismo índice. | Nomic local u OpenAI |
| Fusión (2) | RRF combina los puestos de BM25 y la búsqueda semántica. Un documento presente en ambas listas recibe dos aportaciones. | Índice léxico más Nomic u OpenAI |
| Reordenación (2) | Un segundo modelo vuelve a puntuar los pares de pregunta y documento de RRF local. | BGE en CPU o API de Cohere |
| Agéntica (2) | El modelo decide qué buscar y qué tramos leer. Puede comparar versiones relacionadas antes de responder. | Herramientas SQLite con búsqueda léxica o Dense OpenAI |

El [motor](../app/backend/src/rag_calibrator/strategies.py) ejecuta las siete rutas sin agente. En el chat, BGE reutiliza el modelo y reordena hasta el doble de los resultados solicitados, con un máximo de 50 candidatos y 192 tokens por par. Así se reduce el tiempo de CPU, aunque se pueden perder candidatos o detalles al final del texto. La calibración conserva su recorrido de hasta 50 candidatos sin ese recorte interactivo.

En las dos rutas agénticas, [las herramientas](../app/backend/src/rag_calibrator/retrieval.py) buscan indicios de revisión fechados al inicio del texto. El [agente](../app/backend/src/rag_calibrator/providers.py) contrasta documentos de título muy similar devueltos por una misma búsqueda si quedan llamadas y contexto. Cada lectura queda en la traza. Una fecha de entrega por sí sola no establece la vigencia. Si cambia un requisito, comprueba qué versión se aprobó y cuál sigue en borrador. La detección depende de los resultados recuperados y de cómo se escribieron las fechas.

OpenAI genera las respuestas a partir de la evidencia. Cohere recibe texto solo en su variante. En las rutas sin agente, el sistema coteja cada identificador citado con los documentos recuperados. En las agénticas contrasta los identificadores con las lecturas efectivas y muestra un fragmento por documento. Si ya hay una cita válida, puede añadir otra lectura que contenga una ruta de API mencionada literalmente y ausente en la primera fuente. La presencia de una fuente permite revisar la afirmación, pero no certifica su exactitud.

## De la campaña a la decisión

| Fase | Qué hace el sistema | Qué revisar |
| --- | --- | --- |
| Plan | El [servicio de experimentos](../app/backend/src/rag_calibrator/experiment_service.py) fija la muestra, los candidatos y las restricciones. La aprobación queda vinculada al plan. | Tamaño, consumo previsto y preguntas reservadas. |
| Evaluación | La [calibración](../app/backend/src/rag_calibrator/calibration.py) utiliza las mismas preguntas y generador. Un juez evalúa corrección y completitud. Recall@10 mide cobertura y NDCG@10 considera el orden. | Fallos, referencias disponibles y tiempos p95. |
| Informe | La [API de experimentos](../app/backend/src/rag_calibrator/experiment_api.py) devuelve las mediciones guardadas. El [portal](../app/frontend/src/pages/CalibrationPage.tsx) compara calidad, latencia, coste relativo, exposición y estabilidad. | Comprueba si el líder se mantiene al cambiar los pesos. |

En los informes de referencia, **Por criterio** ordena por una sola métrica. **Multicriterio** permite volver a los pesos originales o simular otros. El radar cambia las series visibles. Estas operaciones conservan las mediciones y no generan nuevas respuestas. La sensibilidad cuenta cuántas combinaciones de pesos gana cada candidato. Un intervalo de confianza de la diferencia que incluya cero deja abierta la posibilidad de empate aun cuando las puntuaciones globales tengan un líder.
