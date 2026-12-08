FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8000
CMD gunicorn app:app --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:$PORT
