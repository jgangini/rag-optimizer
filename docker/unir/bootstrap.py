"""Inject only provider credentials into the API process, outside Docker image metadata."""
import json
import os
from pathlib import Path

import uvicorn

source = Path("/run/credentials/providers")
credentials = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
for name in ("OPENAI_API_KEY", "COHERE_API_KEY"):
    if credentials.get(name):
        os.environ[name] = credentials[name]
del credentials
uvicorn.run("rag_calibrator.api:app", host="0.0.0.0", port=8000, access_log=False)
