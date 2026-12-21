FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim
WORKDIR /app/backend
ENV UV_LINK_MODE=copy PATH="/app/backend/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
COPY app/backend/pyproject.toml app/backend/uv.lock ./
# The VPS has no GPU. Resolve the CPU wheel separately at the locked torch version.
RUN uv export --frozen --no-dev --extra ml --no-emit-project --no-hashes --no-annotate > /tmp/locked \
 && grep -Ev '^(cuda-|nvidia-|torch==|triton==)' /tmp/locked > /tmp/cpu \
 && uv venv && uv pip install --no-cache --no-deps -r /tmp/cpu \
 && uv pip install --no-cache --no-deps --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' /tmp/locked)" \
 && uv pip check
COPY app/backend/src ./src
ENV PYTHONPATH=/app/backend/src
USER 10001:10001
CMD ["python","-m","rag_calibrator","serve","--host","0.0.0.0","--port","8000"]
