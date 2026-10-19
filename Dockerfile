# Core image: runs the ZTF interface, agents, tests and scripts.
# Python 3.11 (the project supports >=3.11,<3.13).
FROM python:3.11-bookworm

ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PYTHONUTF8=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN python -m pip install --upgrade pip

# Copy metadata and sources first to leverage the layer cache
COPY pyproject.toml .
COPY src/ src/
RUN pip install -e ".[dev]"

COPY . .

# NOTE: orbit fitting (Find_Orb via adam-fo) is NOT installed here. It is deferred, needs
# Linux/macOS, and `pip install ".[orbit]"` alone is not enough: adam-fo also needs a separate
# `build-fo` compile step (git, make, g++, wget, network access) before fo() works.
# Add that to this file only when the orbit step is brought back into scope.

CMD ["python", "-m", "pytest"]
