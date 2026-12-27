FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY rag_service ./rag_service
COPY data ./data
RUN useradd -m appuser
USER appuser
ENV RAG_BACKEND=lexical
EXPOSE 8001
CMD ["uvicorn", "rag_service.api:app", "--host", "0.0.0.0", "--port", "8001"]
