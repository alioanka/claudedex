"""Deployment files: nothing public, nothing root, no secret in the image."""
import re
import subprocess
from pathlib import Path

import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def test_compose_restarts_and_keeps_the_dashboard_private():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    bot = services["trading-bot"]
    assert bot["restart"] == "unless-stopped"
    assert bot["ports"] == ["${DASHBOARD_BIND:-127.0.0.1}:8080:8080"]
    for name in ("postgres", "redis"):
        assert all(port.startswith("127.0.0.1:") for port in services[name]["ports"])
    # Without KILL docker's init (root) cannot forward SIGTERM to the bot user.
    assert bot["cap_drop"] == ["ALL"] and "KILL" in bot["cap_add"]


def test_image_never_contains_secrets():
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert {".env", ".env.*", "**/.encryption_key*", "secrets/", "backups/"} <= set(ignored)


def test_env_example_is_complete_and_harmless():
    env = dotenv_values(ROOT / ".env.example")
    flags = re.findall(r'enabled_env_var="([A-Z_]+)"', (ROOT / "main.py").read_text())
    assert not set(flags) - set(env)
    assert env["DRY_RUN"] == "true"
    # A placeholder would be used as if it were a real key or endpoint.
    assert not [k for k, v in env.items() if re.search(r"your", v or "", re.I)]


def test_shell_scripts_parse():
    for script in (ROOT / "scripts").glob("*.sh"):
        assert subprocess.run(["bash", "-n", str(script)]).returncode == 0, script.name
