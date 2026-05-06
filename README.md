# OllamaClaw

A headless agentic workflow automation engine — like N8N but with LLM intelligence at every node.

## What it does

OllamaClaw is a Python API server that runs automated workflows where every step can be powered by an LLM or an expert AI agent. It is:

- **Self-learning** — expert agents accumulate memory from every task they complete
- **Self-healing** — watchdog detects stalled workers and recovers automatically
- **Self-upgrading** — meta-agent benchmarks models and rewrites underperforming expert profiles every 6 hours

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/your-org/ollamaclaw
cd ollamaclaw
```

### 2. Run the setup wizard

```bash
pip install -r requirements.txt
python cli.py setup
```

The wizard will:
- Ask for your LLM provider (Ollama Cloud, OpenRouter, Groq, etc.)
- Let you choose domain packs (Sales, Marketing, Productivity, etc.)
- Optionally configure a domain and generate DNS instructions
- Start the engine and generate your first API key

### 3. Use the API

```bash
# Health check
curl http://localhost:8000/health

# Generate a workflow from natural language
curl -X POST http://localhost:8000/generate/workflow \
  -H "Authorization: Bearer olc_your_key" \
  -H "Content-Type: application/json" \
  -d '{"goal": "summarise a news article from a URL"}'

# Run it
curl -X POST http://localhost:8000/workflows/{id}/run \
  -H "Authorization: Bearer olc_your_key" \
  -d '{"input_data": {"url": "https://example.com/article"}}'

# Watch it execute live
curl -N http://localhost:8000/runs/{run_id}/stream \
  -H "Authorization: Bearer olc_your_key"
```

## LLM Providers

OllamaClaw works with any OpenAI-compatible API:

| Provider | Type | Setup |
|---|---|---|
| Ollama Cloud | Free | ollama.com |
| OpenRouter | Free + Paid | openrouter.ai |
| Groq | Free (fast) | groq.com |
| Together AI | Free tier | together.ai |
| Custom | Any OpenAI-compatible | Your URL + key |

## Domain Packs

Domain packs are pre-built collections of expert profiles and workflow templates for specific use cases.

**Business:** Lead Generation · Marketing · Sales · Accounting · Operations · Logistics · IT · HR · Customer Support · Strategy

**Personal:** Productivity · Finance · Health & Fitness · Learning · Creative · Travel

Install packs:
```bash
python cli.py pack install business/sales
python cli.py pack list
```

## CLI Commands

```
python cli.py setup          # Interactive setup wizard
python cli.py start          # Start the engine
python cli.py stop           # Stop the engine
python cli.py status         # Show system status
python cli.py keygen         # Generate new API key
python cli.py models refresh # Benchmark and update models
python cli.py check-dns      # Check DNS propagation
python cli.py logs           # Tail engine logs
python cli.py pack install <id>   # Install a domain pack
python cli.py pack list           # List installed packs
python cli.py pack update         # Update all packs
```

## API Reference

Full OpenAPI docs available at `http://localhost:8000/docs` when the engine is running.

Key endpoints:

| Method | Path | Description |
|---|---|---|
| POST | /auth/keys | Generate API key (shown once) |
| POST | /generate/workflow | Natural language → workflow DAG |
| POST | /workflows | Create workflow manually |
| POST | /workflows/{id}/run | Execute a workflow |
| GET | /runs/{id}/stream | SSE live event stream |
| GET | /experts | List expert agents |
| GET | /tools | List registered tools |
| POST | /models/refresh | Benchmark + update models |
| GET | /config | View system configuration |
| PATCH | /config | Update configuration |

## WebUI

OllamaClaw is headless by design. The WebUI is a separate project that connects via URL + API Key:

1. Open the WebUI
2. Enter your OllamaClaw URL (e.g. `https://myserver.com`)
3. Enter your API key
4. The WebUI discovers all endpoints via `GET /openapi.json`

## Architecture

- **FastAPI** — async HTTP API
- **Redis Streams** — event bus for real-time workflow events
- **SQLite** — workflow definitions and execution history
- **Ollama Cloud / OpenRouter** — cloud LLM inference (no local GPU needed)
- **Docker Compose** — single-command deployment

## Configuration

System config is in `config.yaml` (no secrets). Secrets (API keys) go in `.env`.

```bash
cp .env.example .env
# Fill in your API keys
```

Key config options:

```yaml
model_categories:
  orchestrator:
    tier: paid       # Use paid (OpenRouter) for complex reasoning
    active: deepseek/deepseek-r1
  agent:
    tier: free       # Use free (Ollama Cloud) for agent tasks
    active: llama3.3
  fast:
    tier: free       # Use free for quick transforms
    active: gemma3:9b

meta_agent:
  enabled: true
  schedule_hours: 6  # Self-upgrade every 6 hours
```

## Self-Upgrade

The meta-agent runs every `schedule_hours` and:
1. **Benchmarks models** — ranks free/paid models by speed + accuracy, sets best as active
2. **Upgrades experts** — rewrites system prompts for underperforming expert agents
3. **Regenerates tools** — fixes tools with high failure rates using LLM

## License

MIT
