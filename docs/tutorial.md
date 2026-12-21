# Compara una respuesta con sus fuentes

## Si ya hay un corpus

En **Home**, abre el navegador del corpus y elige un proyecto con índice léxico. Copia una pregunta que contenga un nombre específico. En **Nuevo chat**, selecciona el mismo proyecto y **Recuperación Léxica — BM25**. Envía la pregunta y despliega **Fuentes consultadas**. Compara el texto citado con el dato que necesitabas. Una cita identifica un documento y conviene comprobar si respalda lo afirmado.

Con el ejemplo descargable, pregunta «¿Durante cuánto tiempo se conservan las solicitudes?». Comprueba que el documento respalde la respuesta «Treinta días». La generación consume saldo de OpenAI.

## Si partes de cero

1. Descarga el ZIP de ejemplo desde **Importar corpus**. Asigna un nombre nuevo y selecciona el archivo. Pulsa **Run**. Espera a que termine la indexación. Nomic requiere sus pesos y código de modelo antes de construir el índice denso.
2. En **Settings**, revisa los proveedores y el modelo del asesor. Usa solo material autorizado para procesamiento externo. La configuración se comparte entre usuarios.
3. Con un benchmark completo y varias preguntas, en **RAG Optimizer**, elige la muestra del proyecto, BM25 y Dense local. Ajusta los pesos hasta sumar 100 %. **RUN** abre la confirmación. Revisa el alcance y el consumo antes de pulsar **Aceptar**. Si omites el contexto, la campaña puede empezar de inmediato.
4. Abre **Reportes** y contrasta **Calidad** y **Latencia** en **Mejor candidato medido por estrategia**. En informes de referencia con pesos, alterna entre *Por criterio* y *Multicriterio*. La primera opción aísla una métrica y la segunda pondera cinco. Comprueba el tamaño de la muestra y los fallos antes de adoptar una configuración.

Una instalación nueva incluye el ZIP de ejemplo con una pregunta y un documento. Sirve para probar la carga y el chat. Para comparar estrategias hace falta un conjunto de evaluación apropiado.

## Probar las nueve estrategias

1. En **Settings**, comprueba OpenAI para la generación y los vectores remotos. Configura Cohere para reordenar con ese proveedor. En **Agent** revisa los modelos de la campaña. Evita compartir documentos confidenciales con servicios externos.
2. En **Nuevo chat**, comprueba que el selector de proyecto indique **léxico + Dense + Dense API**. El ZIP inicial prepara los dos primeros. Si falta Dense API, sigue [estos pasos](#preparar-dense-api-en-docker-local). Revisa las nueve rutas en **Home → Comparar Estrategias RAG**. Esa vista explica cada método. La selección para hacer preguntas se realiza en el chat.
3. Abre **Nuevo chat**, elige el proyecto y marca las nueve opciones en el selector de estrategias. Envía una vez la pregunta del ejemplo. Cada estrategia genera una respuesta independiente y puede consumir saldo.
4. Espera a que finalicen las nueve. Despliega **Fuentes consultadas** en BM25 y BGE. Verifica el identificador y el texto del documento. Si tu corpus contiene dos versiones, pregunta qué cambió, en qué fecha y si la nueva regla se aprobó. Contrasta la respuesta de cada agente con las dos fuentes.
5. Vuelve a abrir el chat desde el historial. Para escoger un método de uso habitual, repite la comparación con preguntas de referencia en **RAG Optimizer**. Una pregunta aislada solo permite comprobar el funcionamiento.

En los informes de referencia, prueba **Por criterio → Latencia** y observa el menor p95. Cambia a **Multicriterio** y revisa los cinco pesos antes de comparar los puestos. En **Resultados y fallos por tipo de pregunta**, usa **Ver motivo** cuando aparezca. Una estrategia puede liderar en promedio y fallar en las preguntas que necesitas resolver.

## Preparar Dense API en Docker local

Este paso envía texto del corpus a OpenAI para calcular vectores y puede generar cargos. Usa un corpus autorizado y comprueba la clave en **Settings**. Si `openai_dense_ready` ya es verdadero, omite la creación. En PowerShell, lista los proyectos del servidor local.

```powershell
$api = 'http://127.0.0.1:8080/api'
Invoke-RestMethod "$api/projects" | Format-Table id, name, openai_dense_ready
```

Copia el identificador del proyecto. Envía la solicitud una sola vez y conserva el identificador de tarea.

```powershell
$projectId = 'ID_DEL_PROYECTO'
$job = Invoke-RestMethod "$api/projects/$projectId/index" -Method Post -ContentType 'application/json' -Body '{"dense":false,"openai_dense":true}'
```

Consulta el estado con el siguiente comando. Repite solo esta consulta hasta ver `completed`. Si falla, revisa el error de la tarea y la configuración. Cuando termine, recarga el chat y verifica los tres índices en el selector.

```powershell
Invoke-RestMethod "$api/jobs/$($job.job_id)"
```
