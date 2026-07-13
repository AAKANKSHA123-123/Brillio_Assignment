FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV AUTH_DISABLED=false
ENV PYTHONPATH=/app

EXPOSE 8000 8501

CMD ["python", "main.py"]
