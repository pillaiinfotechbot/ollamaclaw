"""
Domain pack manager — fetch registry, install/update/remove packs.
Packs are downloaded from github.com/pillaiinfotechbot/ollamaclaw-packs and extracted into /data.
"""
import httpx
import json
import zipfile
import shutil
import yaml
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional
from rich.console import Console
from app.config import get

console = Console()

REGISTRY_URL = "https://raw.githubusercontent.com/pillaiinfotechbot/ollamaclaw-packs/main/registry.json"


def _data_dir() -> Path:
    """Get data directory from env or default."""
    import os
    return Path(os.getenv("DATA_DIR", "./data"))


def _installed_path() -> Path:
    return _data_dir() / "installed_packs.json"


def fetch_registry(timeout: int = 15) -> dict:
    """
    Download registry.json from GitHub.
    Returns dict with 'packs' key mapping pack_id -> {url, version, description, display_name, tags}.
    On failure, returns empty registry with error logged.
    """
    try:
        r = httpx.get(REGISTRY_URL, timeout=timeout, follow_redirects=True)
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        console.print(f"[yellow]Warning: Could not fetch pack registry: {e}[/yellow]")
        return {"packs": {}, "version": "unknown"}


def list_installed() -> list[dict]:
    """
    Read data/installed_packs.json.
    Returns list of {pack, version, installed_at} dicts.
    """
    path = _installed_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
        return data.get("installed", [])
    except Exception:
        return []


def _save_installed(installed: list[dict]) -> None:
    """Write installed_packs.json."""
    path = _installed_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"installed": installed}, indent=2))


def install_pack(pack_id: str, registry: Optional[dict] = None, force: bool = False) -> bool:
    """
    Download and install a pack by ID (e.g. 'business/sales').

    - Fetches registry if not provided
    - Downloads zip from pack's GitHub URL
    - Extracts into /data:
        experts/*.yaml  → data/experts/
        workflows/*.json → installs into SQLite via direct file write to data/workflows/
        tools/*.py      → data/tools/
    - Updates data/installed_packs.json
    - Preserves existing .jsonl memory files (never overwrites them)
    - Returns True on success, False on failure
    """
    if registry is None:
        registry = fetch_registry()

    packs = registry.get("packs", {})
    if pack_id not in packs:
        console.print(f"[red]Pack '{pack_id}' not found in registry.[/red]")
        console.print(f"Available: {', '.join(packs.keys())}")
        return False

    pack_info = packs[pack_id]

    # Check if already installed
    installed = list_installed()
    existing = next((p for p in installed if p["pack"] == pack_id), None)
    if existing and not force:
        console.print(f"[yellow]Pack '{pack_id}' already installed (v{existing['version']}). Use force=True to reinstall.[/yellow]")
        return True

    # Download the pack zip
    pack_url = pack_info.get("url")
    if not pack_url:
        owner_repo = "pillaiinfotechbot/ollamaclaw-packs"
        pack_url = f"https://github.com/{owner_repo}/raw/main/{pack_id}/pack.zip"

    console.print(f"  Downloading [cyan]{pack_id}[/cyan] v{pack_info.get('version', 'latest')}...")

    try:
        r = httpx.get(pack_url, timeout=30, follow_redirects=True)
        r.raise_for_status()
        zip_bytes = r.content
    except (httpx.HTTPError, ValueError) as e:
        console.print(f"[red]  ✗ Download failed: {e}[/red]")
        return False

    # Extract zip into a temp dir then copy files to data/
    import tempfile
    data = _data_dir()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "pack.zip"
        zip_path.write_bytes(zip_bytes)

        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp_path)
        except zipfile.BadZipFile as e:
            console.print(f"[red]  ✗ Invalid zip file: {e}[/red]")
            return False

        # Find the extracted pack root (may be nested)
        # Look for pack.yaml to find root
        pack_roots = list(tmp_path.rglob("pack.yaml"))
        if not pack_roots:
            pack_root = tmp_path
        else:
            pack_root = pack_roots[0].parent

        # Copy experts (preserve .jsonl memory files)
        experts_src = pack_root / "experts"
        if experts_src.exists():
            experts_dst = data / "experts"
            experts_dst.mkdir(parents=True, exist_ok=True)
            for f in experts_src.glob("*.yaml"):
                dst = experts_dst / f.name
                shutil.copy2(f, dst)
            console.print(f"  [green]✓[/green] {len(list(experts_src.glob('*.yaml')))} expert profiles installed")

        # Copy tools
        tools_src = pack_root / "tools"
        if tools_src.exists():
            tools_dst = data / "tools"
            tools_dst.mkdir(parents=True, exist_ok=True)
            for f in tools_src.glob("*.py"):
                dst = tools_dst / f.name
                shutil.copy2(f, dst)
            count = len(list(tools_src.glob("*.py")))
            if count:
                console.print(f"  [green]✓[/green] {count} tools installed")

        # Copy workflows as JSON files to data/workflows/
        workflows_src = pack_root / "workflows"
        if workflows_src.exists():
            workflows_dst = data / "workflows"
            workflows_dst.mkdir(parents=True, exist_ok=True)
            for f in workflows_src.glob("*.json"):
                dst = workflows_dst / f.name
                shutil.copy2(f, dst)
            count = len(list(workflows_src.glob("*.json")))
            if count:
                console.print(f"  [green]✓[/green] {count} workflow templates installed")

    # Update installed_packs.json
    installed = [p for p in installed if p["pack"] != pack_id]  # remove old entry
    installed.append({
        "pack": pack_id,
        "version": pack_info.get("version", "unknown"),
        "display_name": pack_info.get("display_name", pack_id),
        "installed_at": datetime.now(timezone.utc).isoformat()
    })
    _save_installed(installed)

    try:
        import asyncio
        from app.events import emit
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.create_task(emit("PackInstalled", entity_type="pack", entity_id=pack_id,
                                     payload={"pack": pack_id, "version": pack_info.get("version")}))
    except Exception:
        pass

    return True


def update_all() -> dict:
    """
    Compare installed pack versions against registry.
    Download and reinstall packs where registry version > installed version.
    Never overwrites .jsonl memory files.
    Returns {pack_id: "updated"|"up_to_date"|"failed"} dict.
    """
    registry = fetch_registry()
    installed = list_installed()
    results = {}

    for entry in installed:
        pack_id = entry["pack"]
        installed_version = entry.get("version", "0.0.0")
        registry_version = registry.get("packs", {}).get(pack_id, {}).get("version", "0.0.0")

        if _version_gt(registry_version, installed_version):
            console.print(f"Updating {pack_id}: {installed_version} → {registry_version}")
            success = install_pack(pack_id, registry=registry, force=True)
            results[pack_id] = "updated" if success else "failed"
        else:
            results[pack_id] = "up_to_date"

    return results


def remove_pack(pack_id: str) -> bool:
    """
    Remove a pack from installed_packs.json.
    Does NOT delete installed files (expert profiles, tools) — they may be in use.
    Returns True if pack was installed, False if not found.
    """
    installed = list_installed()
    new_installed = [p for p in installed if p["pack"] != pack_id]
    if len(new_installed) == len(installed):
        console.print(f"[yellow]Pack '{pack_id}' is not installed.[/yellow]")
        return False
    _save_installed(new_installed)
    console.print(f"[green]✓ Pack '{pack_id}' removed from installed list.[/green]")
    console.print("[dim]Note: Installed files (experts, tools, workflows) were not deleted.[/dim]")
    return True


def _version_gt(v1: str, v2: str) -> bool:
    """Return True if v1 > v2 using simple tuple comparison."""
    try:
        return tuple(int(x) for x in v1.split(".")) > tuple(int(x) for x in v2.split("."))
    except Exception:
        return False
