# MMOLTRPG Agents runtime image.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# Install dependencies first (better layer caching).
COPY pyproject.toml ./
RUN uv sync --no-install-project --frozen || uv sync --no-install-project

COPY . .

# Agents + data live in the image; mount a volume for persistent state.
RUN uv sync --frozen || uv sync

ENV MMOLTRPG_DATABASE_URL=/app/data/mmoltrpg.db \
    MMOLTRPG_AGENTS_DIR=/app/agents

VOLUME ["/app/data"]

# Default entrypoint runs every configured agent.
ENTRYPOINT ["uv", "run", "mmoltrpg"]
CMD ["start", "--all"]
