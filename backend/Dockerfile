FROM python:3.12-slim
WORKDIR /app
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EASYOCR_MODULE_PATH=/tmp/easyocr
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY requirements-ai.txt .
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url ${TORCH_INDEX_URL} \
    && pip install --no-cache-dir -r requirements-ai.txt
COPY requirements-rag.txt .
RUN pip install --no-cache-dir -r requirements-rag.txt
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./alembic.ini
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
