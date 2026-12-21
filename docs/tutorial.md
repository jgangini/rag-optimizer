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
