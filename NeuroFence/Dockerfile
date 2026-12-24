# NeuroFence — run the scanner in a network-less, read-only container.
#   docker build -t neurofence .
#   docker run --rm --network none -v /path/to/models:/models:ro \
#              -v "$PWD/reports:/app/reports" neurofence scan /models/suspect --prompts 20000
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir transformers safetensors numpy matplotlib
COPY neurofence/ ./neurofence/
COPY desktop/ ./desktop/
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 MPLCONFIGDIR=/tmp/mpl
ENTRYPOINT ["python", "-m", "neurofence"]
CMD ["--help"]
