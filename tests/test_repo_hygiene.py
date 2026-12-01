"""The submission must never contain a real API key, and the pipeline dependencies must be pinned."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"}
KEY_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"(?i)(?:api[_-]?key|token|secret)\s*[=:]\s*['\"]?(?!your|changeme|<|\$\{)[A-Za-z0-9_\-]{24,}"),
]


def tracked_text_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.parts) & SKIP_DIRS) and p.name != ".env" and p.suffix.lower() in {
            ".py", ".md", ".txt", ".yml", ".yaml", ".ini", ".json", ".csv", ".sql", ".example", ".toml", "", ".mako"
        } and p.stat().st_size < 2_000_000:
            yield p


def test_no_api_keys_in_the_repository():
    offenders = []
    for p in tracked_text_files():
        if p.name == "test_repo_hygiene.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        offenders += [f"{p.relative_to(ROOT)}: {m.group(0)[:12]}…" for pat in KEY_PATTERNS for m in pat.finditer(text)]
    assert not offenders, offenders


def test_env_file_is_ignored_by_git_and_docker():
    for name in (".gitignore", ".dockerignore"):
        lines = {l.strip() for l in (ROOT / name).read_text().splitlines()}
        assert ".env" in lines, f".env missing from {name}"


def test_env_example_has_no_real_key():
    values = dict(
        l.split("=", 1) for l in (ROOT / ".env.example").read_text().splitlines() if "=" in l and not l.lstrip().startswith("#")
    )
    assert values["LLM_API_KEY"].split("#")[0].strip() == ""
    assert values["HF_TOKEN"].split("#")[0].strip() == ""


def test_requirements_are_pinned():
    for name in ("requirements.txt", "ui/requirements.txt"):
        for line in (ROOT / name).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "--")):
                continue
            assert "==" in line, f"{name}: '{line}' is not pinned"


def test_report_matches_the_code():
    from app.u3_agent import SYSTEM_PROMPT
    from app.u3_chunking import CHUNK_WORDS, OVERLAP_WORDS

    report = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    assert SYSTEM_PROMPT in report
    assert f"{CHUNK_WORDS} words per chunk with an overlap of {OVERLAP_WORDS} words" in report
    assert "Team members" in report
