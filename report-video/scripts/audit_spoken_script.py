"""Count only spoken P1–P38 text; headings, Chinese cues and appendix are excluded.

Words are English words (contractions/hyphenations count once) or number tokens.
The delivered script spells quantities out so the count matches its spoken form.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "report-video/planning/easy-spoken-speech.md"
TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.'’\-][A-Za-z0-9]+)*")


def audit():
    text = SCRIPT.read_text(encoding="utf-8").split("## 附：")[0]
    blocks = re.split(r"(?m)^### .*?\bP(\d+)\b.*$", text)
    counts = {}
    for i in range(1, len(blocks), 2):
        page = int(blocks[i])
        lines = [line for line in blocks[i + 1].splitlines()
                 if line.strip() and not line.startswith(("#", ">", "---", "**主讲"))]
        spoken = " ".join(lines)
        counts[page] = len(TOKEN.findall(spoken))
    assert sorted(counts) == list(range(1, 39)), sorted(counts)
    speakers = {"Junhao Huang": sum(counts[p] for p in range(1, 20)),
                "Kunlong Shen": sum(counts[p] for p in range(20, 30)),
                "Bowen Chen": sum(counts[p] for p in range(30, 39))}
    total = sum(speakers.values())
    return {"counting_rule": TOKEN.pattern, "per_slide": counts,
            "per_speaker": speakers, "total": total,
            "minutes_at_wpm": {str(wpm): round(total / wpm, 3) for wpm in (88, 90, 95)}}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
