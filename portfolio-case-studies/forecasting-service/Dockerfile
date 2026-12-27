FROM python:3.12-slim
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-postgres.txt
COPY forecast_service ./forecast_service
COPY sql ./sql
RUN useradd -m appuser && mkdir -p /app/artifacts && chown -R appuser /app
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "python -m forecast_service --seed && exec uvicorn forecast_service.api:app --host 0.0.0.0 --port 8000"]
