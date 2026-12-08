# Optional. Build & run from lab10/:
#   docker build -t lab10-service .
#   docker run -p 8000:8000 lab10-service
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY artifacts ./artifacts
COPY data ./data
COPY config.json .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
