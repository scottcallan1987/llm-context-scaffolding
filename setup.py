#!/usr/bin/env python3
"""Interactive setup for Context Scaffolding research benchmark.

Checks prerequisites, starts infrastructure, and pulls models.

Usage:
    python setup.py
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error


def _log(msg):
    print(msg, flush=True)


def _check_ollama():
    """Check Ollama is installed and running."""
    _log("\n[1/4] Checking Ollama...")
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            _log(f"  Ollama running. {len(models)} models available.")
            return True
    except (urllib.error.URLError, ConnectionError):
        _log("  ERROR: Ollama is not running.")
        _log("  Install: https://ollama.com/download")
        _log("  Then start it and run this script again.")
        return False


def _check_docker_and_qdrant():
    """Check Docker and start Qdrant. Optional -- benchmark works without it."""
    _log("\n[2/4] Checking Docker + Qdrant (optional)...")

    # Check if Qdrant is already running
    try:
        req = urllib.request.Request("http://localhost:6333/healthz")
        with urllib.request.urlopen(req, timeout=2):
            _log("  Qdrant already running.")
            return True
    except (urllib.error.URLError, ConnectionError):
        pass

    # Try Docker
    try:
        result = subprocess.run(
            ["docker", "--version"], capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            raise FileNotFoundError
        _log(f"  {result.stdout.strip()}")
    except (FileNotFoundError, subprocess.SubprocessError):
        _log("  Docker not available. Skipping Qdrant.")
        _log("  (The core benchmark works without Qdrant.)")
        _log("  (Qdrant is needed for context engine and cortex subsystems.)")
        return False

    # Try to start Qdrant
    try:
        result = subprocess.run(
            ["docker", "compose", "up", "-d"],
            capture_output=True, text=True, timeout=60,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        if result.returncode != 0:
            _log(f"  Docker compose failed: {result.stderr.strip()[:200]}")
            _log("  Skipping Qdrant. Core benchmark will still work.")
            return False

        # Wait for health check
        for i in range(30):
            try:
                req = urllib.request.Request("http://localhost:6333/healthz")
                with urllib.request.urlopen(req, timeout=2):
                    _log("  Qdrant ready.")
                    return True
            except (urllib.error.URLError, ConnectionError):
                time.sleep(1)

        _log("  Qdrant did not become healthy. Skipping.")
        return False
    except Exception as e:
        _log(f"  Could not start Qdrant: {e}")
        _log("  Core benchmark will still work without it.")
        return False


def _select_models():
    """Interactive model selection."""
    _log("\n[3/4] Select models to benchmark:")

    models = [
        ("qwen3.5:2b", "~2.7GB download, ~3GB VRAM"),
        ("qwen3.5:4b", "~3.4GB download, ~4GB VRAM  [recommended]"),
        ("qwen3.5:9b", "~6.6GB download, ~7GB VRAM"),
        ("qwen3.5:27b", "~17.4GB download, ~18GB VRAM"),
    ]

    for i, (name, desc) in enumerate(models, 1):
        _log(f"  [{i}] {name:15s} ({desc})")
    _log(f"  [A] All of the above")
    _log("")

    while True:
        choice = input("  Enter choices (e.g., 1,2 or A): ").strip().upper()
        if choice == "A":
            return [m[0] for m in models]
        try:
            indices = [int(c.strip()) for c in choice.split(",")]
            if all(1 <= i <= len(models) for i in indices):
                return [models[i - 1][0] for i in indices]
        except ValueError:
            pass
        _log("  Invalid choice. Try again.")


def _pull_models(selected):
    """Pull selected models via Ollama API."""
    _log("\n[4/4] Pulling models...")

    # Check what's already available
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            available = {m["name"] for m in data.get("models", [])}
    except Exception:
        available = set()

    for model in selected:
        if model in available:
            _log(f"  {model} -- already available")
            continue

        _log(f"  {model} -- pulling (this may take a few minutes)...")
        try:
            payload = json.dumps({"name": model, "stream": False}).encode()
            req = urllib.request.Request(
                "http://localhost:11434/api/pull",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                resp.read()
            _log(f"  {model} -- ready")
        except Exception as e:
            _log(f"  {model} -- FAILED: {e}")
            _log(f"  You can manually pull with: ollama pull {model}")


def _check_gpu():
    """Check GPU VRAM availability."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            free_mb = [int(x.strip()) for x in result.stdout.strip().split("\n")]
            total_free_gb = sum(free_mb) / 1024
            _log(f"\n  GPU VRAM available: {total_free_gb:.1f}GB across {len(free_mb)} GPU(s)")
            return total_free_gb
    except FileNotFoundError:
        _log("\n  WARNING: nvidia-smi not found. GPU VRAM check skipped.")
    return None


def main():
    _log("=" * 60)
    _log("Context Scaffolding - Research Benchmark Setup")
    _log("=" * 60)

    if not _check_ollama():
        sys.exit(1)

    qdrant_available = _check_docker_and_qdrant()

    selected = _select_models()
    _pull_models(selected)
    _check_gpu()

    # Save config
    config = {
        "models": selected,
        "ollama_host": "http://localhost:11434",
        "qdrant_available": qdrant_available,
    }
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    _log(f"\n{'=' * 60}")
    _log("Setup complete!")
    _log(f"  Models: {', '.join(selected)}")
    _log(f"  Qdrant: {'available' if qdrant_available else 'not available (benchmark still works)'}")
    _log(f"  Config: {config_path}")
    _log(f"\n  Run: python benchmark.py")
    _log(f"{'=' * 60}")


if __name__ == "__main__":
    main()
