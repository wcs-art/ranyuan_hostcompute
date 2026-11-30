# 保存测试产出：tests/integration/tmp/<用例名>/，每条用例运行前清空自己的目录
import re
import shutil
from pathlib import Path

import pytest

ARTIFACT_ROOT = Path(__file__).parent / "tmp"


@pytest.fixture
def artifacts(request):
    name = re.sub(r"[^\w.-]", "_", request.node.name)
    d = ARTIFACT_ROOT / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def pytest_terminal_summary(terminalreporter):
    if not ARTIFACT_ROOT.exists():
        return
    files = sorted(p for p in ARTIFACT_ROOT.rglob("*") if p.is_file())
    terminalreporter.write_sep("-", "artifacts")
    terminalreporter.write_line(f"{ARTIFACT_ROOT}  ({len(files)} files)")
    for p in files:
        terminalreporter.write_line(f"  {p.relative_to(ARTIFACT_ROOT)}")
