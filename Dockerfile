FROM python:3.9-slim

WORKDIR /app

# Upgrade pip and build tools first
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[dev]"

# Copy source
COPY . .

# Install the package in editable mode
RUN pip install --no-cache-dir -e ".[dev]"

EXPOSE 8080

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8080"]
