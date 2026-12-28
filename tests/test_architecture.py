"""Architecture and portability guardrails for MozzareLLM."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "mozzarellm"


def test_no_stray_python_or_notebook_files_at_repo_root() -> None:
    """Keep the repo root clean; scripts belong in benchmarks/ or examples/, code in mozzarellm/."""
    stray = sorted(
        p.name for p in REPO_ROOT.iterdir() if p.is_file() and p.suffix in {".py", ".ipynb"}
    )
    assert not stray, f"Move root-level code files out of repo root: {stray}"


@pytest.mark.parametrize(
    "path",
    sorted(PACKAGE_DIR.rglob("*.py")),
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
def test_no_machine_paths_or_system_tmp_in_package(path: Path) -> None:
    """Site paths belong in .env/config; temp files belong in repo-local ./tmp/ or tempfile."""
    text = path.read_text(encoding="utf-8")
    forbidden = (
        "/" + "lab/",
        "/" + "home/",
        "/" + "Users/",
        '"/tmp/',
        "'/tmp/",
    )
    found = [tok for tok in forbidden if tok in text]
    assert not found, f"{path.relative_to(REPO_ROOT)} contains forbidden tokens: {found}"
