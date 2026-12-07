FROM python:3.13-slim
WORKDIR /app
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py features.py index.html ./
COPY models/demo_v2.joblib ./models/demo_v2.joblib
COPY data/scenarios.json ./data/scenarios.json
COPY evidence/run.json evidence/drift.json ./evidence/
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
