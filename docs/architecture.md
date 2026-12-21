# Cómo responde el chat

![El chat envía una pregunta al control de sesión. FastAPI recupera fragmentos y pide una respuesta a OpenAI. SQLite guarda el historial.](assets/arquitectura.png)

En la instalación privada, la lectura comienza abajo a la izquierda. La flecha 401 devuelve al cliente una denegación si la petición a la API carece de sesión. Las flechas de la derecha separan la generación externa del almacenamiento del historial. [Abrir la figura vectorial](assets/arquitectura.svg).

1. El [cliente React](../app/frontend/src/pages/ChatPage.tsx) envía la pregunta y la estrategia. El [servidor web](../docker/unir/server.mjs) comprueba la cookie y el origen de las escrituras. Una sesión válida dura dos horas. Las páginas privadas redirigen al formulario y la API devuelve 401 sin lanzar el diálogo nativo.
2. La [API](../app/backend/src/rag_calibrator/api.py) comprueba la solicitud. En el recorrido BM25, [ChatService](../app/backend/src/rag_calibrator/services.py) busca en el índice léxico. La recuperación es local al servidor. La generación envía la pregunta y fragmentos a OpenAI. La respuesta incluye los documentos cuyos identificadores cita el modelo.
3. [ProjectStore](../app/backend/src/rag_calibrator/storage.py) registra mensajes y ejecuciones en SQLite. Una pregunta sin respuesta válida puede dejar una ejecución fallida. La selección múltiple transmite avances por estrategia.
4. La calibración utiliza el mismo backend y registra un plan por campaña. El [comparador](../app/frontend/src/components/CalibrationAnalyticsPanel.tsx) permite variar criterios sin recalcular respuestas en informes de referencia con pesos guardados. Las simulaciones de pesos dejan intactas las puntuaciones archivadas.

El Compose local usa Nginx y escucha en la interfaz local. El [despliegue UNIR](../docker/unir/README.md) mantiene el backend en su red privada. El acceso compartido permite cargar y eliminar proyectos, cambiar los ajustes y generar consumo. No ofrece aislamiento entre participantes.
