#!/usr/bin/env python3
"""
OllamaClaw CLI — setup wizard and management commands.
Usage: python cli.py setup
"""
import typer
import subprocess
import os
import time
from pathlib import Path
from typing import Optional
import httpx
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm, IntPrompt

app = typer.Typer(help="OllamaClaw — Agentic Workflow Engine CLI")
models_app = typer.Typer(help="Model management commands")
app.add_typer(models_app, name="models")
pack_app = typer.Typer(help="Domain pack management")
app.add_typer(pack_app, name="pack")
console = Console()

PROVIDERS = [
    {"id": "openrouter",   "name": "OpenRouter",   "url": "https://openrouter.ai/api/v1",    "key_env": "PRIMARY_PROVIDER_API_KEY",  "info": "Free + paid models — openrouter.ai"},
    {"id": "ollama_cloud", "name": "Ollama Cloud", "url": "https://api.ollama.com/v1",       "key_env": "PRIMARY_PROVIDER_API_KEY",  "info": "Free models — ollama.com"},
    {"id": "groq",         "name": "Groq",         "url": "https://api.groq.com/openai/v1",  "key_env": "PRIMARY_PROVIDER_API_KEY",  "info": "Free, ultra-fast — groq.com"},
    {"id": "together",     "name": "Together AI",  "url": "https://api.together.xyz/v1",     "key_env": "PRIMARY_PROVIDER_API_KEY",  "info": "Free tier — together.ai"},
    {"id": "custom",       "name": "Custom",       "url": None,                               "key_env": "PRIMARY_PROVIDER_API_KEY",  "info": "Any OpenAI-compatible API"},
]

PROJECT_ROOT = Path(__file__).parent


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _get_port_from_config() -> int:
    """Read server.port from config.yaml, default 8000."""
    config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        try:
            with open(config_path) as f:
                data = yaml.safe_load(f)
            return int(data.get("server", {}).get("port", 8000))
        except Exception:
            pass
    return 8000


def _read_env_value(key: str) -> Optional[str]:
    """Read a value from .env file."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return None
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            if k.strip() == key:
                return v.strip()
    return None


def _write_env_file(values: dict):
    """Write/update .env file preserving existing keys."""
    env_path = PROJECT_ROOT / ".env"
    existing: dict = {}

    if env_path.exists():
        with open(env_path) as f:
            lines = f.readlines()
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#") or "=" not in stripped:
                continue
            k, _, v = stripped.partition("=")
            existing[k.strip()] = v.strip()

    # Merge new values over existing
    existing.update(values)

    with open(env_path, "w") as f:
        for k, v in existing.items():
            f.write(f"{k}={v}\n")


def _update_config_yaml(updates: dict):
    """Update specific keys in config.yaml using dot-notation path dict.

    updates format: {"server.port": 8080, "providers.primary.name": "groq"}
    """
    config_path = PROJECT_ROOT / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}

    for dotpath, value in updates.items():
        keys = dotpath.split(".")
        node = data
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value

    with open(config_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def _test_provider_connection(base_url: str, api_key: str, model: str) -> tuple[bool, str]:
    """Test LLM provider connection. Returns (success, message)."""
    try:
        r = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
            },
            timeout=15,
        )
        if r.status_code in (200, 201):
            return True, "Connected"
        return False, f"HTTP {r.status_code}: {r.text[:200]}"
    except httpx.TimeoutException:
        return False, "Connection timed out"
    except Exception as e:
        return False, str(e)


def _print_dns_instructions(hostname: str, server_ip: str):
    """Print Rich panel with DNS setup instructions."""
    subdomain, _, domain = hostname.partition(".")

    console.print(Panel(
        f"""[bold]Add this DNS A record at your domain registrar:[/bold]

  Type   Name          Value           TTL
  ─────  ────────────  ──────────────  ────
  [green]A[/green]      [green]{subdomain:<12}[/green]  [green]{server_ip:<14}[/green]  300

[bold]Step-by-step:[/bold]

[bold cyan]Cloudflare (recommended)[/bold cyan]
  1. Login → select {domain} → DNS → Add record
  2. Type: A  |  Name: {subdomain}  |  IPv4: {server_ip}  |  Proxy: DNS only (grey)
  3. Save → once working, switch to Proxied (orange) for DDoS protection

[bold cyan]GoDaddy[/bold cyan]
  1. My Products → {domain} → DNS → Add
  2. Type: A  |  Host: {subdomain}  |  Points to: {server_ip}  |  TTL: 600

[bold cyan]Namecheap[/bold cyan]
  1. Domain List → Manage → Advanced DNS → Add New Record
  2. A Record  |  Host: {subdomain}  |  Value: {server_ip}  |  TTL: 300

[bold cyan]Other registrars[/bold cyan]
  Add an A record: {subdomain} → {server_ip}

[dim]DNS propagation takes 5 min–48 hours. Run:[/dim]
  [bold]python cli.py check-dns[/bold]

[dim]SSL certificate auto-generates on first HTTPS request via Let's Encrypt.[/dim]""",
        title="[bold green]DNS Setup Instructions[/bold green]",
        border_style="green"
    ))


def _generate_caddyfile(hostname: str, include_webui: bool):
    """Write Caddyfile to project root."""
    caddy_path = PROJECT_ROOT / "Caddyfile"
    lines = [
        f"{hostname} {{",
        "    reverse_proxy app:8000",
        "}",
    ]
    if include_webui:
        lines += [
            "",
            f"{hostname}/ui* {{",
            "    reverse_proxy webui:3000",
            "}",
        ]
    with open(caddy_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _update_docker_compose_with_domain(hostname: str):
    """Add webui + caddy services and volumes to docker-compose.yml."""
    dc_path = PROJECT_ROOT / "docker-compose.yml"
    if not dc_path.exists():
        console.print(f"[red]✗ docker-compose.yml not found at {dc_path}[/red]")
        return
    with open(dc_path) as f:
        data = yaml.safe_load(f)

    services = data.setdefault("services", {})
    services["webui"] = {
        "image": "ollamaclaw/webui:latest",
        "environment": [f"VITE_API_URL=https://{hostname}"],
        "restart": "unless-stopped",
    }
    services["caddy"] = {
        "image": "caddy:2-alpine",
        "ports": ["80:80", "443:443"],
        "volumes": [
            "./Caddyfile:/etc/caddy/Caddyfile",
            "caddy_data:/data",
            "caddy_config:/config",
        ],
        "depends_on": ["app", "webui"],
        "restart": "unless-stopped",
    }

    volumes = data.setdefault("volumes", {})
    volumes["caddy_data"] = {}
    volumes["caddy_config"] = {}

    with open(dc_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def _update_docker_compose_local_webui():
    """Add webui service with exposed port 3000 (no caddy)."""
    dc_path = PROJECT_ROOT / "docker-compose.yml"
    if not dc_path.exists():
        console.print(f"[red]✗ docker-compose.yml not found at {dc_path}[/red]")
        return
    with open(dc_path) as f:
        data = yaml.safe_load(f)

    services = data.setdefault("services", {})
    services["webui"] = {
        "image": "ollamaclaw/webui:latest",
        "ports": ["3000:3000"],
        "restart": "unless-stopped",
    }

    with open(dc_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def _detect_server_ip() -> Optional[str]:
    """Detect public IP using ifconfig.me."""
    try:
        r = httpx.get("https://ifconfig.me", timeout=5)
        return r.text.strip()
    except Exception:
        return None


def _docker_start():
    """Run docker compose up -d and wait for health."""
    result = subprocess.run(["docker", "info"], capture_output=True)
    if result.returncode != 0:
        console.print(Panel(
            "Docker is not running or not installed.\n\n"
            "Install Docker Desktop: https://docs.docker.com/get-docker/\n\n"
            "Or run without Docker:\n"
            "  pip install -r requirements.txt\n"
            "  uvicorn app.main:app --reload",
            title="[red]Docker Not Found[/red]",
            border_style="red"
        ))
        raise typer.Exit(1)

    console.print("Starting OllamaClaw...")
    try:
        subprocess.run(["docker", "compose", "up", "-d", "--build"], check=True)
    except subprocess.CalledProcessError as e:
        console.print(f"[red]✗ Failed to start engine: docker compose exited with code {e.returncode}[/red]")
        console.print("[dim]Run: docker compose logs — to see what went wrong[/dim]")
        raise typer.Exit(1)

    port = _get_port_from_config()
    url = f"http://localhost:{port}/health"
    console.print(f"Waiting for engine at {url} ...")
    for i in range(30):
        try:
            r = httpx.get(url, timeout=2)
            if r.status_code == 200:
                console.print(f"[green]✓ Engine live at http://localhost:{port}[/green]")
                return
        except Exception:
            pass
        time.sleep(2)
    console.print("[yellow]Engine started but health check timed out. Check: docker compose logs[/yellow]")


def _generate_first_api_key(port: int):
    """POST /auth/keys and display the key prominently."""
    try:
        r = httpx.post(
            f"http://localhost:{port}/auth/keys",
            json={"name": "default"},
            timeout=10,
        )
        data = r.json()
        key = data.get("key", "")
        console.print(Panel(
            f"[bold yellow]{key}[/bold yellow]\n\n"
            "[dim]This key is shown ONCE. Save it now.\n"
            f"Use it as: Authorization: Bearer {key}[/dim]\n\n"
            "[dim]Connect your WebUI with:[/dim]\n"
            f"  URL: http://localhost:{port}\n"
            f"  Key: {key}",
            title="[bold green]Your API Key (shown once — save this now!)[/bold green]",
            border_style="yellow",
        ))
    except Exception as e:
        console.print(
            f"[yellow]Could not auto-generate key: {e}. "
            "Run: python cli.py keygen --name default[/yellow]"
        )


# ---------------------------------------------------------------------------
# setup command — interactive wizard
# ---------------------------------------------------------------------------

@app.command()
def setup():
    """Interactive setup wizard — configure providers, domain, WebUI, and start engine."""
    console.print(Panel(
        "[bold cyan]Welcome to OllamaClaw[/bold cyan]\n\n"
        "This wizard will configure your agentic workflow engine.\n"
        "Press [bold]Ctrl+C[/bold] at any time to abort.",
        title="OllamaClaw Setup",
        border_style="cyan",
    ))

    try:
        _wizard()
    except KeyboardInterrupt:
        console.print("\n[yellow]Setup aborted.[/yellow]")
        raise typer.Exit(0)


def _wizard():
    """Main wizard logic — separated so KeyboardInterrupt is caught cleanly."""
    env_values: dict = {}
    config_updates: dict = {}

    # ------------------------------------------------------------------
    # STEP 1: Primary LLM Provider
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 1 of 6 — Primary LLM Provider[/bold]")
    for i, p in enumerate(PROVIDERS, 1):
        console.print(f"  [{i}] {p['name']:<14}  {p['info']}")

    choice = IntPrompt.ask("Choose provider", default=1)
    choice = max(1, min(choice, len(PROVIDERS)))
    primary = PROVIDERS[choice - 1]

    primary_base_url = primary["url"]
    primary_test_model = "openai/gpt-4o-mini"  # sensible default for most providers

    if primary["id"] == "custom":
        primary_base_url = Prompt.ask("Enter base URL (e.g. http://localhost:11434/v1)")
        primary_test_model = Prompt.ask("Enter a model name for connection test", default="llama3")
    elif primary["id"] == "ollama_cloud":
        primary_test_model = "llama3"
    elif primary["id"] == "groq":
        primary_test_model = "llama-3.3-70b-versatile"
    elif primary["id"] == "together":
        primary_test_model = "meta-llama/Llama-3-8b-chat-hf"

    primary_key = Prompt.ask(f"API key for {primary['name']}", password=True)

    # Test connection
    with console.status("Testing connection..."):
        ok, msg = _test_provider_connection(primary_base_url, primary_key, primary_test_model)

    if ok:
        console.print("[green]✓ Connected[/green]")
    else:
        console.print(f"[red]✗ Connection failed: {msg}[/red]")
        if not Confirm.ask("Continue anyway?", default=False):
            raise typer.Exit(0)

    env_values["PRIMARY_PROVIDER_API_KEY"] = primary_key
    config_updates["providers.primary.name"] = primary["id"]
    config_updates["providers.primary.base_url"] = primary_base_url
    config_updates["providers.primary.key_env"] = "PRIMARY_PROVIDER_API_KEY"

    # ------------------------------------------------------------------
    # STEP 2: Fallback Provider (Optional)
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 2 of 6 — Fallback Provider (Optional)[/bold]")
    add_fallback = Confirm.ask("Add a fallback provider for reliability?", default=False)

    if add_fallback:
        fallback_choices = [p for p in PROVIDERS if p["id"] != primary["id"]]
        for i, p in enumerate(fallback_choices, 1):
            console.print(f"  [{i}] {p['name']:<14}  {p['info']}")

        fb_choice = IntPrompt.ask("Choose fallback provider", default=1)
        fb_choice = max(1, min(fb_choice, len(fallback_choices)))
        fallback = fallback_choices[fb_choice - 1]

        fb_base_url = fallback["url"]
        if fallback["id"] == "custom":
            fb_base_url = Prompt.ask("Enter fallback base URL")

        fallback_key = Prompt.ask(f"API key for {fallback['name']}", password=True)

        env_values["FALLBACK_PROVIDER_API_KEY"] = fallback_key
        config_updates["providers.fallback.name"] = fallback["id"]
        config_updates["providers.fallback.base_url"] = fb_base_url
        config_updates["providers.fallback.key_env"] = "FALLBACK_PROVIDER_API_KEY"

    # ------------------------------------------------------------------
    # STEP 3: Assistant Type
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 3 of 6 — Assistant Type[/bold]")
    console.print("  [1] Personal")
    console.print("  [2] Business")
    console.print("  [3] Both")
    console.print("  [4] Skip for now")

    assistant_choice = IntPrompt.ask("What kind of assistant are you setting up?", default=4)
    assistant_choice = max(1, min(assistant_choice, 4))
    assistant_type_map = {1: "personal", 2: "business", 3: "both", 4: "skip"}
    assistant_type = assistant_type_map[assistant_choice]

    if assistant_type != "skip":
        env_values["ASSISTANT_TYPE"] = assistant_type

    # ------------------------------------------------------------------
    # STEP 4: Domain Pack Selection
    # ------------------------------------------------------------------
    console.rule("[bold]Step 4 of 6 — Domain Packs[/bold]")

    wizard_state: dict = {}

    if assistant_type != "skip":
        # Try to fetch registry
        console.print("Fetching available packs from registry...")
        try:
            from app.packs import fetch_registry, install_pack
            registry = fetch_registry(timeout=10)
            packs = registry.get("packs", {})

            if packs:
                # Filter by assistant type
                filtered = {}
                for pid, info in packs.items():
                    if assistant_type == "both":
                        filtered[pid] = info
                    elif pid.startswith(assistant_type + "/"):
                        filtered[pid] = info

                if filtered:
                    console.print(f"\nAvailable packs ({len(filtered)}):")
                    pack_ids = list(filtered.keys())
                    for i, pid in enumerate(pack_ids, 1):
                        info = filtered[pid]
                        console.print(f"  [{i}] [cyan]{pid}[/cyan] — {info.get('description', '')}")

                    console.print("\nEnter pack numbers to install (comma-separated), or press Enter to skip:")
                    selection = Prompt.ask("Packs", default="")

                    selected_packs = []
                    if selection.strip():
                        for s in selection.split(","):
                            s = s.strip()
                            try:
                                idx = int(s) - 1
                                if 0 <= idx < len(pack_ids):
                                    selected_packs.append(pack_ids[idx])
                            except ValueError:
                                pass

                    if selected_packs:
                        console.print(f"\nWill install: {', '.join(selected_packs)}")
                        # Store for install after start
                        wizard_state["packs_to_install"] = selected_packs
                        wizard_state["registry"] = registry
                    else:
                        console.print("[dim]No packs selected.[/dim]")
                else:
                    console.print(f"[dim]No packs available for type '{assistant_type}'.[/dim]")
            else:
                console.print("[dim]Registry empty or unavailable. Packs can be installed later with: python cli.py pack install[/dim]")
        except Exception as e:
            console.print(f"[yellow]Could not load pack registry: {e}. Install packs later with: python cli.py pack install[/yellow]")
    else:
        console.print("[dim]Skipped — no assistant type selected.[/dim]")

    # ------------------------------------------------------------------
    # STEP 5: Server Settings
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 5 of 6 — Server Settings[/bold]")
    port = IntPrompt.ask("Port", default=8000)
    data_dir = Prompt.ask("Data directory", default="./data")
    concurrency = IntPrompt.ask("Worker concurrency", default=10)

    config_updates["server.port"] = port
    config_updates["engine.worker_concurrency"] = concurrency
    env_values["DATA_DIR"] = data_dir

    # ------------------------------------------------------------------
    # STEP 5b: Web UI
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 5b of 6 — Web UI (Optional)[/bold]")
    install_webui = Confirm.ask("Install the OllamaClaw Web UI?", default=True)

    domain_hostname: Optional[str] = None
    server_ip: Optional[str] = None

    if install_webui:
        domain_input = Prompt.ask(
            "Enter your domain (e.g. https://cmdcenter.example.com) or press Enter to skip",
            default="",
        )

        if domain_input.strip():
            # Parse hostname: strip scheme and path
            hostname_raw = domain_input.strip()
            for prefix in ("https://", "http://"):
                if hostname_raw.startswith(prefix):
                    hostname_raw = hostname_raw[len(prefix):]
            domain_hostname = hostname_raw.split("/")[0].strip()

            # Detect public IP
            with console.status("Detecting server public IP..."):
                server_ip = _detect_server_ip()

            if not server_ip:
                console.print("[yellow]Could not auto-detect public IP.[/yellow]")
                server_ip = Prompt.ask("Enter your server's public IP address")

            # Generate Caddyfile
            _generate_caddyfile(domain_hostname, include_webui=True)
            console.print(f"[green]✓ Caddyfile written[/green]")

            # Update docker-compose.yml
            _update_docker_compose_with_domain(domain_hostname)
            console.print("[green]✓ docker-compose.yml updated[/green]")

            # Update CORS
            config_updates["server.cors_origins"] = [f"https://{domain_hostname}"]

            env_values["DOMAIN"] = domain_hostname

            _print_dns_instructions(domain_hostname, server_ip)

        else:
            console.print("[dim]Running in local mode. WebUI will be at http://localhost:3000[/dim]")
            _update_docker_compose_local_webui()
            console.print("[green]✓ docker-compose.yml updated (local WebUI)[/green]")

    # ------------------------------------------------------------------
    # STEP 6: Write config + Start
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 6 of 6 — Write Config & Start[/bold]")

    # Build summary table
    summary = Table(title="Configuration Summary", show_header=True)
    summary.add_column("Setting", style="cyan")
    summary.add_column("Value")

    summary.add_row("Primary Provider", primary["name"])
    summary.add_row("Primary Base URL", primary_base_url)
    summary.add_row("Port", str(port))
    summary.add_row("Data Directory", data_dir)
    summary.add_row("Worker Concurrency", str(concurrency))
    summary.add_row("Assistant Type", assistant_type)
    if install_webui:
        if domain_hostname:
            summary.add_row("WebUI Domain", domain_hostname)
            summary.add_row("Server IP", server_ip or "unknown")
        else:
            summary.add_row("WebUI", "Local (localhost:3000)")
    else:
        summary.add_row("WebUI", "Not installed")

    console.print(summary)

    # Write files
    _write_env_file(env_values)
    console.print("[green]✓ .env written[/green]")

    _update_config_yaml(config_updates)
    console.print("[green]✓ config.yaml updated[/green]")

    # Start engine?
    if Confirm.ask("Start the engine now?", default=True):
        _docker_start()
        if wizard_state.get("packs_to_install"):
            console.print("\nInstalling selected packs...")
            from app.packs import install_pack
            for pack_id in wizard_state["packs_to_install"]:
                install_pack(pack_id, registry=wizard_state.get("registry"), force=False)
        _generate_first_api_key(port)
    else:
        console.print(
            "\n[dim]To start later, run:[/dim]\n"
            "  [bold]python cli.py start[/bold]"
        )

    console.print(
        Panel(
            "[green]Setup complete![/green]\n\n"
            f"  Engine:   http://localhost:{port}\n"
            f"  Docs:     http://localhost:{port}/docs\n"
            "  Status:   python cli.py status\n"
            "  Logs:     python cli.py logs",
            title="[bold green]OllamaClaw Ready[/bold green]",
            border_style="green",
        )
    )


# ---------------------------------------------------------------------------
# start command
# ---------------------------------------------------------------------------

@app.command()
def start():
    """Start the OllamaClaw engine."""
    _docker_start()
    port = _get_port_from_config()
    _generate_first_api_key(port)


# ---------------------------------------------------------------------------
# stop command
# ---------------------------------------------------------------------------

@app.command()
def stop():
    """Stop the OllamaClaw engine."""
    subprocess.run(["docker", "compose", "down"])
    console.print("[green]✓ OllamaClaw stopped.[/green]")


# ---------------------------------------------------------------------------
# status command
# ---------------------------------------------------------------------------

@app.command()
def status():
    """Show system status as Rich tables."""
    port = _get_port_from_config()
    api_key = os.environ.get("OLLAMACLAW_KEY") or _read_env_value("OLLAMACLAW_KEY")

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    base = f"http://localhost:{port}"

    # Check if engine is up
    try:
        health = httpx.get(f"{base}/health", timeout=5).json()
    except Exception:
        console.print(
            Panel(
                f"Engine is offline.\n\nRun: [bold]python cli.py start[/bold]",
                title="[red]Engine Offline[/red]",
                border_style="red",
            )
        )
        raise typer.Exit(1)

    # Table 1 — System
    sys_table = Table(title="System", show_header=True)
    sys_table.add_column("Component", style="cyan")
    sys_table.add_column("Status")
    sys_table.add_row("API", f"[green]online (port {port})[/green]")
    sys_table.add_row("Version", str(health.get("version", "unknown")))
    sys_table.add_row("Redis", "[green]✓[/green]" if health.get("redis") else "[red]✗[/red]")
    sys_table.add_row("Database", "[green]✓[/green]" if health.get("db") else "[red]✗[/red]")
    console.print(sys_table)

    # Table 2 — Model Categories
    models_table = Table(title="Model Categories", show_header=True)
    models_table.add_column("Name", style="cyan")
    models_table.add_column("Tier")
    models_table.add_column("Active Model")
    models_table.add_column("Score")

    try:
        models_data = httpx.get(f"{base}/models", headers=headers, timeout=5).json()
        categories = models_data if isinstance(models_data, list) else models_data.get("categories", [])
        for cat in categories:
            models_table.add_row(
                str(cat.get("name", "")),
                str(cat.get("tier", "")),
                str(cat.get("active", "")),
                str(cat.get("score", "—")),
            )
    except Exception:
        models_table.add_row("[dim]unavailable[/dim]", "", "", "")

    console.print(models_table)

    # Table 3 — Experts
    experts_table = Table(title="Experts", show_header=True)
    experts_table.add_column("Name", style="cyan")
    experts_table.add_column("Task Count")
    experts_table.add_column("Success %")

    try:
        experts_data = httpx.get(f"{base}/experts", headers=headers, timeout=5).json()
        experts_list = experts_data if isinstance(experts_data, list) else experts_data.get("experts", [])
        for ex in experts_list:
            experts_table.add_row(
                str(ex.get("name", "")),
                str(ex.get("task_count", "0")),
                str(ex.get("success_pct", "—")),
            )
    except Exception:
        experts_table.add_row("[dim]unavailable[/dim]", "", "")

    console.print(experts_table)

    # Table 4 — Tools
    tools_table = Table(title="Tools", show_header=True)
    tools_table.add_column("Name", style="cyan")
    tools_table.add_column("Call Count")
    tools_table.add_column("Fail %")

    try:
        tools_data = httpx.get(f"{base}/tools", headers=headers, timeout=5).json()
        tools_list = tools_data if isinstance(tools_data, list) else tools_data.get("tools", [])
        for tool in tools_list:
            tools_table.add_row(
                str(tool.get("name", "")),
                str(tool.get("call_count", "0")),
                str(tool.get("fail_pct", "—")),
            )
    except Exception:
        tools_table.add_row("[dim]unavailable[/dim]", "", "")

    console.print(tools_table)


# ---------------------------------------------------------------------------
# keygen command
# ---------------------------------------------------------------------------

@app.command()
def keygen(name: str = typer.Option("default", help="Key name")):
    """Generate a new API key."""
    port = _get_port_from_config()
    try:
        r = httpx.post(f"http://localhost:{port}/auth/keys", json={"name": name}, timeout=10)
        r.raise_for_status()
        data = r.json()
        console.print(Panel(
            f"[bold yellow]{data['key']}[/bold yellow]",
            title="New API Key (shown once)",
            border_style="yellow",
        ))
    except httpx.ConnectError:
        console.print("[red]✗ Engine is offline. Run: python cli.py start[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]✗ Failed to generate key: {e}[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# pack subcommands
# ---------------------------------------------------------------------------

@pack_app.command("install")
def pack_install(
    pack_id: str = typer.Argument(..., help="Pack ID e.g. business/sales"),
    force: bool = typer.Option(False, "--force", help="Reinstall even if already installed"),
):
    """Install a domain pack from the registry."""
    from app.packs import fetch_registry, install_pack
    console.print("Fetching registry...")
    registry = fetch_registry()
    success = install_pack(pack_id, registry=registry, force=force)
    if success:
        console.print(f"[green]✓ Pack '{pack_id}' installed.[/green]")
    else:
        raise typer.Exit(1)


@pack_app.command("list")
def pack_list():
    """List installed packs."""
    from app.packs import list_installed
    installed = list_installed()
    if not installed:
        console.print("[yellow]No packs installed. Run: python cli.py pack install business/sales[/yellow]")
        return
    table = Table(title="Installed Packs")
    table.add_column("Pack ID")
    table.add_column("Display Name")
    table.add_column("Version")
    table.add_column("Installed At")
    for p in installed:
        table.add_row(
            p["pack"],
            p.get("display_name", "—"),
            p.get("version", "—"),
            p.get("installed_at", "—")[:10],
        )
    console.print(table)


@pack_app.command("update")
def pack_update():
    """Update all installed packs to latest versions."""
    from app.packs import update_all
    results = update_all()
    for pack_id, status in results.items():
        colour = "green" if status == "updated" else "blue" if status == "up_to_date" else "red"
        console.print(f"  [{colour}]{pack_id}: {status}[/{colour}]")


@pack_app.command("remove")
def pack_remove(pack_id: str = typer.Argument(..., help="Pack ID to remove")):
    """Remove a pack from the installed list."""
    from app.packs import remove_pack
    remove_pack(pack_id)


# ---------------------------------------------------------------------------
# models refresh subcommand
# ---------------------------------------------------------------------------

@models_app.command("refresh")
def models_refresh(
    key: str = typer.Option(..., envvar="OLLAMACLAW_KEY", help="API key"),
):
    """Refresh model rankings from providers."""
    port = _get_port_from_config()
    try:
        r = httpx.post(
            f"http://localhost:{port}/models/refresh",
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
        )
        console.print_json(r.text)
    except Exception as e:
        console.print(f"[red]Failed to refresh models: {e}[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# check-dns command
# ---------------------------------------------------------------------------

@app.command("check-dns")
def check_dns():
    """Check DNS propagation for configured domain."""
    domain = _read_env_value("DOMAIN")
    if not domain:
        console.print("[yellow]No domain configured. Run: python cli.py setup[/yellow]")
        raise typer.Exit()

    resolvers = [
        ("8.8.8.8",        "Google"),
        ("1.1.1.1",        "Cloudflare"),
        ("208.67.222.222", "OpenDNS"),
    ]

    table = Table(title=f"DNS Propagation: {domain}")
    table.add_column("Resolver")
    table.add_column("Provider")
    table.add_column("Status")
    table.add_column("IP")

    for ip, name in resolvers:
        try:
            result = subprocess.run(
                ["nslookup", domain, ip],
                capture_output=True,
                text=True,
                timeout=5,
            )
            lines = result.stdout.splitlines()
            resolved_ip = None
            for line in lines:
                if "Address:" in line and ip not in line:
                    resolved_ip = line.split("Address:")[-1].strip()
            if resolved_ip:
                table.add_row(ip, name, "[green]✓ propagated[/green]", resolved_ip)
            else:
                table.add_row(ip, name, "[yellow]✗ not yet[/yellow]", "—")
        except Exception as e:
            table.add_row(ip, name, "[red]error[/red]", str(e))

    console.print(table)
    console.print("\n[dim]Run again in a few minutes if not fully propagated.[/dim]")


# ---------------------------------------------------------------------------
# logs command
# ---------------------------------------------------------------------------

@app.command()
def logs(
    follow: bool = typer.Option(True, "--follow/--no-follow", "-f/-F", help="Follow log output"),
):
    """Tail docker compose logs."""
    cmd = ["docker", "compose", "logs"]
    if follow:
        cmd.append("-f")
    subprocess.run(cmd)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
