# Portal privado de RAG Optimizer

El portal completo sirve React, chat, importación por ZIP, calibración, informes y Settings. Requiere Linux, Docker Compose v2, Node 24.2 o posterior y un proxy HTTPS para `unir.cloudtechnext.net`. La API solo escucha en la red interna de Compose. No publiques su puerto ni el puerto 8081 de Node.

## Preparar la distribución

Desde la raíz del repositorio, en una máquina de compilación de confianza, ejecuta lo siguiente.

```bash
docker build -f docker/unir/Dockerfile -t vps-unir-api:full-5 .
npm --prefix app/frontend ci
npm --prefix app/frontend run build -- --mode unir
mkdir -p docker/unir/runtime/site
cp -R app/frontend/dist/. docker/unir/runtime/site/
cp docker/unir/{server.mjs,login.html,test.mjs} docker/unir/runtime/
node --test docker/unir/runtime/test.mjs
```

Usa Bash y un directorio de distribución nuevo en cada versión. Transporta la imagen con `docker save` y `docker load` si compilas en otro equipo. Comprueba las sumas SHA-256 antes de activar archivos recibidos.

## Primera instalación

1. En el host, prepara `/opt/vps-unir` con `compose.json`, `Caddyfile` y un archivo vacío `index.html` para el montaje de compatibilidad. Dentro de `full/` instala `runtime/`, `portal.yaml` y `bootstrap.py`. Usa `full/state` con propietario 10001 y modo 0700. Los datos y copias de seguridad se gestionan aparte.
2. Prepara `full/models` como caché Hugging Face de solo lectura. Replica las carpetas de Nomic Embed, su código Nomic BERT y BGE con los hashes de [la configuración de ejemplo](../../.env.example). Conserva los enlaces a blobs, los directorios `snapshots` y los punteros `refs/main` de Nomic. La API trabaja sin descargas de modelos. Sin esta caché puede responder al control de salud y fallar al indexar.
3. Genera un verificador para el usuario compartido `unir` en el host con Node. Desde `/opt/vps-unir/full`, en una terminal Bash privada como administrador, ejecuta el bloque siguiente.

```bash
umask 077
read -rs -p 'Contraseña de acceso ' pass
printf '%s' "$pass" | node runtime/server.mjs hash > runtime/verifier.json
unset pass
chown 65532:65532 runtime/verifier.json
chmod 0400 runtime/verifier.json
```

4. El destino inicial es Home. Para abrir una conversación ya presente en la base de datos, indica su identificador en `LANDING_CHAT` en `full/.env`. Mantén ese archivo fuera de Git.
5. Desde `/opt/vps-unir`, prepara la red y activa los servicios.

```bash
docker compose -p vps-unir -f compose.json create
docker compose -f full/portal.yaml up -d --wait
docker compose -p vps-unir -f compose.json up -d --wait
```

6. Enruta únicamente este dominio al puerto local 18191. [edge.caddy](edge.caddy) muestra el destino para un proxy en el host. Conserva el resto de rutas. El origen HTTPS también se valida en [server.mjs](server.mjs). Si cambias de dominio, actualiza el origen y su prueba.

## Permisos, consumo y operación

La sesión dura dos horas y se almacena en memoria. Reiniciar el servicio web cierra todas las sesiones. Quien conoce la contraseña puede cambiar ajustes, importar y borrar proyectos, usar el chat e iniciar campañas con coste. Solo se admiten cargas por archivo desde la web. El alta por ruta del servidor queda reservada al entorno local. Rota la contraseña al terminar el acceso compartido.

OpenAI permite generar respuestas y evaluar campañas. Cohere se usa para su reordenador. Settings guarda los cambios de proveedor en el estado privado del backend. Protege las copias de ese volumen. Para aprovisionar por sistema, el administrador puede instalar [la unidad de systemd](vps-unir-credentials.service) en `/etc/systemd/system/`. Con autorización del titular, cifra en el host un objeto JSON con las claves necesarias (`OPENAI_API_KEY`, `COHERE_API_KEY`) por entrada estándar con `systemd-creds encrypt --name=providers - /opt/vps-unir/providers.cred`. Activa la unidad antes de iniciar la API. [El arranque](bootstrap.py) lee el archivo temporal en memoria. Tras una rotación reinicia la unidad y recrea solo el servicio api para renovar el montaje. No registres valores ni copies credenciales en imágenes o repositorios.

Comprueba [el acceso y la carga de ejemplo](../../docs/testing.md) tras cada cambio. Conserva la imagen y los archivos de la versión anterior y una copia consistente de SQLite y sus índices antes de actualizar. Si la prueba falla, restaura la distribución y las etiquetas previas y recrea solo los servicios afectados. Si se cambió el esquema de almacenamiento, restaura el estado compatible con la API detenida.
