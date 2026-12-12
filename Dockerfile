FROM python:3.12-slim
WORKDIR /app
COPY requirements-lite.txt .
RUN pip install --no-cache-dir -r requirements-lite.txt
ARG WITH_DENSE=0
RUN if [ "$WITH_DENSE" = "1" ]; then pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir sentence-transformers; fi
COPY . .
ENV LLM_PROVIDER=mock RETRIEVAL_MODE=bm25 YOLO_WEIGHTS=/app/models/disabled.pt
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0"]
