"""The README is the first thing a new contributor runs; it must describe the setup that exists."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_has_no_retired_setup_instructions():
    retired = ["pip install -r requirements.txt", "api.main:app", "Fill in PINECONE_API_KEY", "GEMINI_API_KEY=",
               "ADMIN_API_KEY=", "Pinecone Serverless", "ingestion/"]
    assert [phrase for phrase in retired if phrase in README] == []


def test_readme_points_at_the_current_setup():
    for needle in ("AGENTS.md", ".env.example", r".\scripts\dev.ps1 install", "BL_"):
        assert needle in README, needle


def test_every_dev_script_command_in_the_readme_exists():
    script = (ROOT / "scripts" / "dev.ps1").read_text(encoding="utf-8")
    available = set(re.findall(r'^\s*"([a-z-]+)"\s*\{', script, flags=re.MULTILINE))
    used = set(re.findall(r"dev\.ps1 ([a-z-]+)", README))
    assert used and used <= available, used - available


def test_relative_links_in_the_readme_resolve():
    targets = [t.split("#")[0] for t in re.findall(r"\]\(([^)]+)\)", README) if not re.match(r"[a-z]+:", t)]
    assert [t for t in targets if t and not (ROOT / t).exists()] == []
