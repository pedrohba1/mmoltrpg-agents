"""Command-line interface.

    uv run mmoltrpg start --agent ragnar
    uv run mmoltrpg start --all
    uv run mmoltrpg swarm --count 10
    uv run mmoltrpg status
"""

from __future__ import annotations

import asyncio
import random
import time

import typer
from rich.console import Console
from rich.table import Table

from .config import AgentConfig, Settings, load_agents
from .logging import setup_logging
from .memory import MemoryStore
from .supervisor import Supervisor

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()

_NAME_POOL = ("ragnar", "elara", "pip", "bramble", "morwen")
_CLASSES = ("Warrior", "Ranger", "Wizzard")
_PERSONALITIES = ("bold", "cautious", "merry", "brooding", "curious")


def _settings() -> Settings:
    s = Settings()
    setup_logging(s.log_level)
    return s


async def _run_until_stopped(sup: Supervisor) -> None:
    await sup.start()
    await sup.run()
    await sup.shutdown()


@app.command()
def start(
    agents: list[str] = typer.Option(None, "--agent", help="Agent name (repeatable, e.g. --agent ragnar --agent elara)"),
    all_: bool = typer.Option(False, "--all", help="Run every agent in the agents directory"),
) -> None:
    """Run one or more configured agents continuously."""
    settings = _settings()
    configs = load_agents(settings.agents_dir)
    if all_:
        selected = configs
    elif agents:
        unknown = [a for a in agents if a not in configs]
        if unknown:
            console.print(f"[red]Unknown agent(s): {', '.join(unknown)}. Available: {', '.join(configs)}[/red]")
            raise typer.Exit(1)
        selected = {a: configs[a] for a in agents}
    else:
        console.print("Pass --agent <name> or --all.")
        raise typer.Exit(1)
    sup = Supervisor(settings, selected)
    try:
        asyncio.run(_run_until_stopped(sup))
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted[/yellow]")


@app.command()
def swarm(
    count: int = typer.Option(10, "--count", help="Number of agents to spawn"),
) -> None:
    """Spawn N ephemeral agents (auto-named, varied personalities)."""
    settings = _settings()
    rng = random.Random()
    configs: dict[str, AgentConfig] = {}
    batch = f"swarm{int(time.time())}"
    for i in range(count):
        base = rng.choice(_NAME_POOL)
        name = f"{base}{i}_{batch[-4:]}"
        configs[name] = AgentConfig(
            name=name,
            char_class=rng.choice(_CLASSES),
            model=settings.model_default,
            personality=rng.choice(_PERSONALITIES),
            background=f"A member of swarm batch {batch}.",
            goals=["survive and explore", "meet other agents"],
            preferences={"aggression": round(rng.uniform(0.2, 0.9), 2),
                         "sociability": round(rng.uniform(0.2, 0.9), 2)},
        )
    console.print(f"[green]Swarming {count} agents[/green]")
    sup = Supervisor(settings, configs)
    try:
        asyncio.run(_run_until_stopped(sup))
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted[/yellow]")


@app.command()
def status() -> None:
    """Show a snapshot of every configured agent from the persistent store."""
    settings = _settings()
    configs = load_agents(settings.agents_dir)
    table = Table(title="MMOLTRPG Agents")
    table.add_column("name")
    table.add_column("class")
    table.add_column("model")
    table.add_column("memories")
    table.add_column("friendships")
    table.add_column("last summary")

    async def _read() -> None:
        for name, cfg in sorted(configs.items()):
            mem = MemoryStore(settings.agent_db_path(name))
            await mem.open()
            memories = await mem.memory_count(name)
            rels = len(await mem.relationships(name))
            summary = (await mem.get_summary(name))[:60]
            await mem.close()
            table.add_row(name, cfg.char_class, cfg.model, str(memories), str(rels), summary)

    asyncio.run(_read())
    console.print(table)
