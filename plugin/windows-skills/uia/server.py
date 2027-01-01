import sys
from pathlib import Path

# Match the bundled workbook verifier: prefer the same source tree as the skill.
src = Path(__file__).resolve().parents[3] / 'src'
if (src / 'skydive_agent' / 'desktop_skills' / 'uia.py').is_file():
    sys.path.insert(0, str(src))

from skydive_agent.desktop_skills import serve
from skydive_agent.desktop_skills.uia import controls


if __name__ == "__main__":
    serve("windows_controls", controls)
