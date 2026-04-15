FROM python:3.11-slim-bullseye

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    ffmpeg \
    libavdevice-dev \
    libavfilter-dev \
    libavformat-dev \
    libavcodec-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY just_trained_models /models/just_trained_models
COPY pca_newbuild /models/pca_newbuild

COPY backend /app

ENV HOST=0.0.0.0
ENV PORT=8080
ENV REPOSITORY_SERVICE_URL=${REPOSITORY_SERVICE_URL:-http://repository_service:8001}
ENV MODEL_DIR=${MODEL_DIR:-/models/just_trained_models}
ENV PCA_PATH=${PCA_PATH:-/models/pca_newbuild/pca_transformers_10comp_reconstructed.joblib}

EXPOSE 8080

CMD ["python", "server.py"]
