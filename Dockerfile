# Build Stage
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy codebase
COPY . .

# Expose ports
EXPOSE 8000
EXPOSE 8501

# Command to start API
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
