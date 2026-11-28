
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir --upgrade pip && python -m pip install --no-cache-dir --force-reinstall -r requirements.txt

COPY api.py .
COPY sentinelguard_xgboost_tuned.pkl .

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
