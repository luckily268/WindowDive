import sys
from pathlib import Path

# The isolated MCP interpreter ignores PYTHONPATH. Prefer the bundled verifier
# over an editable install from another checkout when running from source.
src = Path(__file__).resolve().parents[3] / "src"
if (src / "skydive_agent" / "desktop_skills" / "workbook_check.py").is_file():
    sys.path.insert(0, str(src))

from skydive_agent.desktop_skills import serve
from skydive_agent.desktop_skills.workbook_check import workbook_check


if __name__ == "__main__":
    serve("workbook_check", workbook_check)
