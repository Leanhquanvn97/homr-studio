# HOMR Studio — Multi-Page Sheet Music OMR Server (CUDA 12 + cuDNN default; supports CPU build)
ARG HOMR_BACKEND=cuda
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ARG HOMR_BACKEND
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH="/opt/venv/bin:/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /app

RUN uv venv --python 3.12 /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-cache \
        "homr[${HOMR_BACKEND}]" \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.32.0" \
        "python-multipart>=0.0.12" \
        "pypdfium2>=4.30.0" \
        "pillow>=10.4.0"

# Pre-download HOMR ONNX model weights into the image so first scan is instant
RUN homr --init

COPY app /app/app

EXPOSE 8100

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8100/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "1"]
