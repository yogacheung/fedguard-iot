FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    iptables \
    nftables \
    sudo \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY fedguard/ ./fedguard/
COPY scripts/ ./scripts/

RUN pip install --no-cache-dir -e .

EXPOSE 8080
EXPOSE 8081

CMD ["uvicorn", "fedguard.dashboard.server:app", "--host", "0.0.0.0", "--port", "8080"]
