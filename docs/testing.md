# Validación reproducible

Ejecuta desde la raíz con Python 3.11 o superior, uv, Node 24 y npm. Usa una base de datos temporal sin claves reales para las pruebas automatizadas.

```powershell
Push-Location app/backend
uv sync --frozen --extra dev
$env:RAG_CALIBRATOR_SKIP_DOTENV='1'
uv run --no-sync ruff check src tests
uv run --no-sync pytest tests
Pop-Location
npm --prefix app/frontend ci
npm --prefix app/frontend run test:run
npm --prefix app/frontend run build -- --mode unir
```

El conjunto comprueba los contratos de la API y la CLI, los informes, la navegación y el comparador. Para trabajar con modelos locales instala también el extra `ml`. Las pruebas del servidor de acceso se ejecutan con la distribución web preparada según la [guía de despliegue](../docker/unir/README.md).

## Comprobación de una instalación

En **Docker local**, abre [Home](http://127.0.0.1:8080/home). Nginx sirve la aplicación y reenvía las consultas a la API sin iniciar sesión. Comprueba la descarga del ZIP y la importación.

En el **portal privado**, abre el dominio sin sesión. El formulario debe aparecer sin diálogo nativo. Una petición directa a `/api/projects` debe devolver 401. Tras iniciar sesión comprueba Home, un chat guardado, Settings y los informes disponibles. Verifica que el navegador permita descargar el ZIP de ejemplo. Cierra sesión y vuelve a probar el acceso directo.

Para probar la importación usa un proyecto desechable. Verifica que el índice termine y que el navegador muestre filas antes de probar el chat con un proveedor. Las llamadas reales no forman parte de la suite sin conexión.

## Regresión del chat

Las pruebas de proveedores comprueban identificadores completos, etiquetas de cita y límites de BGE. Las de agentes distinguen una revisión fechada de un vencimiento y comprueban que el agente lea un documento relacionado solo si queda presupuesto de herramientas. Las de servicio verifican las fuentes devueltas al cliente.

Para una [prueba real con nueve estrategias](tutorial.md#probar-las-nueve-estrategias), usa un corpus autorizado. Anota por ejecución el estado, la duración, la versión citada y si el documento respalda la respuesta. Distingue la primera carga de BGE de las consultas posteriores. Para medir el efecto en calidad repite una muestra representativa manteniendo fijos corpus, preguntas y modelo.
