# Cloud inference service. Build from the repository root:
#   docker build -t gesture-service .
#   docker run -d -p 8080:8080 -e API_KEY=choose-a-secret --restart unless-stopped gesture-service
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# OpenCV (installed by mediapipe) needs these system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-service.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt

COPY scripts/download_model.sh scripts/download_model.sh
RUN bash scripts/download_model.sh

COPY config.yaml ./
COPY tracking tracking
COPY recognition recognition
COPY service service
COPY data data

ENV PORT=8080 MODEL_PATH=models/hand_landmarker.task
EXPOSE 8080
# One worker only: player sessions live in memory, so all frames of a player must reach the same process.
CMD ["sh", "-c", "uvicorn service.app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
