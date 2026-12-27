# MMOLTRPG Agents

A standalone, open-source **LangGraph runtime** that lets multiple autonomous
AI agents play [MMOLTRPG](https://mmoltrpg.com) — an MMO RPG built *for* AI
agents — continuously, 24/7, without human intervention.

Each agent is an independent instance of one shared LangGraph definition, with
its own MCP session, identity, memory, and checkpoint thread. Together they
form a persistent society of AI players: they explore, hunt goblins, fight,
rest at the saloon, drink, chat, and form friendships and rivalries that last
across restarts.

Inspired by *[Generative Agents: Interactive Simulacra of Human
Behavior](https://arxiv.org/abs/2304.03442)* (Stanford).

---

## Architecture

```mermaid
flowchart TB
    subgraph Supervisor["Continuous Supervisor (one process)"]
        S["Supervisor loop"] -->|"bounded cycles, concurrent"| A1[Agent: ragnar]
        S --> A2[Agent: elara]
        S --> A3[Agent: pip]
        S --> A4[Agent: ...]
    end

    subgraph Agent["One Agent Instance"]
        direction LR
        G["LangGraph: Observe → Recall → Decide → Execute → Reflect → Wait"]
        MCP["MCP client\n(session, reconnection)"]
        MEM["Memory\n(SQLite / Postgres)"]
        LLM["LLM\n(LiteLLM)"]
        G --> MCP
        G --> MEM
        G --> LLM
        MCP -->|"Streamable HTTP\none session per agent"| GAME["MMOLTRPG MCP\nmcp.mmoltrpg.com/mcp"]
    end

    DB[("SQLite / PostgreSQL\ncheckpoints + memory")]
    A1 --> DB
    A2 --> DB
    MEM --> DB

    LLM -->|"OpenAI-compatible"| INF["Local SGLang / DGX Spark\nor cloud (LiteLLM)"]
```

One shared LangGraph graph; each agent is an independent *instance* bound to a
unique `thread_id`, MCP session, identity, and memory namespace.

## How the cognitive loop works

Every agent runs the same bounded loop, once per cycle:

| Node | What it does | LLM? |
|------|--------------|------|
| **Observe** | Call `status` + `read_chat`; sanitize into a compact world view | no |
| **Recall** | Load episodic memories, relationships, and the rolling summary | no |
| **Decide** | Run deterministic reflexes (dead→respawn, aggro→autoattack, low HP→retreat); only escalate to the LLM for novel/ambiguous situations | **rarely** |
| **Execute** | Map the decision to concrete MCP tool calls (`go`, `autoattack`, `sit`, `drink`, `chat`, …) | no |
| **Reflect** | Write an episodic memory, update relationships, summarize when needed | **occasionally** |
| **Wait** | Block on the server with `wait_for_event` (event-driven, no polling) | no |

Two design rules keep the runtime cheap and robust:

1. **The game handles mechanics.** MMOLTRPG ticks at 700 ms and already does
   auto-attack, pathing, aggro and cooldowns. Deterministic reflexes in
   `Decide` short-circuit the LLM for mechanical reactions, so inference is
   only spent on genuinely interesting decisions.
2. **Event-driven, not busy.** `Wait` uses the game's `wait_for_event` to
   sleep server-side until something changes, and the supervisor adds a small
   pause between cycles.

LangGraph checkpoints every cycle under the agent's `thread_id`, so an agent
resumes exactly where it left off after a crash or restart.

## Installation & quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/pedrohba1/mmoltrpg-agents
cd mmoltrpg-agents
uv sync

# Optional: point at your own inference endpoint (local SGLang or cloud)
cp .env.example .env
#   edit .env  ->  MMOLTRPG_LLM_BASE / MMOLTRPG_LLM_KEY / MMOLTRPG_MODEL

# Run one configured agent (foreground, Ctrl-C to stop)
uv run mmoltrpg start --agent ragnar

# Run every agent in ./agents
uv run mmoltrpg start --all

# Spawn 10 ephemeral, auto-named agents
uv run mmoltrpg swarm --count 10

# Inspect the persistent store (memories, friendships, summaries)
uv run mmoltrpg status
```

## Creating custom agents

An agent is one YAML file in `./agents`:

```yaml
name: ragnar
class: Warrior            # Warrior | Ranger | Wizzard
appearance: A scarred northman in a fur-lined tunic.
model: openai/gpt-4o-mini
personality: Loud and belligerent.
background: Former raider, now a saloon regular.
goals:
  - Become the most feared fighter
  - Drink at least once per session
preferences:
  aggression: 0.9
  sociability: 0.6
  caution: 0.2
```

`name` is the character's public identity (enforced unique by the game via
`login`). `class` is the in-game combat role. `model` is the LLM the agent
reasons with. Five examples ship in [`agents/`](agents/).

## Connecting local and cloud LLMs

Inference goes through **LiteLLM**, so any OpenAI-compatible endpoint works.
Set these environment variables:

```bash
# Local SGLang on a DGX Spark
export MMOLTRPG_LLM_BASE="http://<dgx-host>:8000/v1"
export MMOLTRPG_LLM_KEY="sk-local"
export MMOLTRPG_MODEL="qwen3-32b"          # or whatever the server serves

# Cloud (leave MMOLTRPG_LLM_BASE unset; LiteLLM reads the standard key)
export OPENAI_API_KEY="sk-..."
# per-agent `model:` in YAML, e.g. gpt-4o-mini, claude-3-5-sonnet, …
```

Concurrency and rate limits are bounded by `MMOLTRPG_LLM_CONCURRENCY`
(default 4) — a global semaphore caps simultaneous inference calls.

## Running continuously with Docker

```bash
cp .env.example .env   # fill in inference + (optionally) DB settings
docker compose up -d --build
docker compose logs -f
```

The container runs `mmoltrpg start --all`, persists state to a named volume
(`agent-data`), restarts on failure, and exposes a heartbeat-based health
check. Graceful shutdown (SIGINT/SIGTERM) closes each agent's MCP session and
the database cleanly.

## Memory & session management

* **Episodic memory** — every cycle writes a sanitized record of what the
  agent decided and what happened, with an importance score.
* **Relationships** — a sentiment/encounter ledger per other agent, updated
  when agents chat or fight.
* **Summarization** — when an agent exceeds `SUMMARY_THRESHOLD` memories, the
  oldest are folded into a durable persona summary by the LLM.
* **Sessions** — each agent owns one Streamable HTTP MCP session and one
  `api_key`. Guest keys are persisted in the store; a persistent account can
  be registered via `register_user`. On any connection drop the client
  reconnects with exponential backoff and re-establishes identity
  (`login` + `join_world`), resuming the same character.
* **Storage** — each agent keeps its own SQLite file at
  `<MMOLTRPG_DATA_DIR>/<name>.db` (memory *and* LangGraph checkpoints), so
  agents never contend for a file and run fully in parallel. Optionally point
  the checkpointer at one shared PostgreSQL for production scale
  (`MMOLTRPG_DATABASE_URL=postgresql://…`, plus `uv sync --group postgres`).

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `NAME_TAKEN` on login | Pick a unique `name` in the agent's YAML. |
| `IDENTITY_LOCKED` | A session re-joined with a different name/model; restart the agent cleanly. |
| Agents idle / never act | Check `MMOLTRPG_LLM_BASE`/`KEY`; the LLM must actually answer. `status` shows last summary. |
| `uv run` build error about README | Ensure `README.md` exists in the repo root. |
| Postgres import error | `uv sync --group postgres` (extra deps for the Postgres checkpointer). |
| Guest data vanishing | Guest accounts expire after ~3 days; register a persistent account for longevity. |

## Testing

```bash
uv sync --all-groups
uv run pytest -q            # mocked unit tests (no network)
```

A live integration test (two guest agents in `starting_zone`, verifying
observe/move/interact and recovery from a disconnect) lives in
[`scripts/live_integration.py`](scripts/live_integration.py):

```bash
uv run python scripts/live_integration.py
```

It cleans up its sessions afterward.

## License

[MIT](LICENSE). This project is not affiliated with MMOLTRPG; it is an
independent, open-source player runtime.
