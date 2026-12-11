"""Count only spoken P1–P37 text; headings, Chinese cues and appendix are excluded.

Words are English words (contractions/hyphenations count once) or number tokens.
The delivered script spells quantities out so the count matches its spoken form.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "report-video/planning/easy-spoken-speech.md"
TOKEN = re.compile(r"[A-Za-z0-9]+(?:[.'’\-][A-Za-z0-9]+)*")
SPEAKING_RATES = (80, 85, 88, 90, 95)
PAUSE_SECONDS = 45


def load_spoken_pages():
    text = SCRIPT.read_text(encoding="utf-8").split("## 附：")[0]
    blocks = re.split(r"(?m)^### .*?\bP(\d+)\b.*$", text)
    pages = {}
    for i in range(1, len(blocks), 2):
        page = int(blocks[i])
        if page in pages:
            raise ValueError(f"Duplicate script section for P{page}")
        lines = [line for line in blocks[i + 1].splitlines()
                 if line.strip() and not line.startswith(("#", ">", "---", "**主讲"))]
        pages[page] = " ".join(lines)
    assert sorted(pages) == list(range(1, 38)), sorted(pages)
    return pages


def audit():
    counts = {page: len(TOKEN.findall(spoken)) for page, spoken in load_spoken_pages().items()}
    speakers = {"Junhao Huang": sum(counts[p] for p in range(1, 19)),
                "Kunlong Shen": sum(counts[p] for p in range(19, 29)),
                "Bowen Chen": sum(counts[p] for p in range(29, 38))}
    total = sum(speakers.values())
    return {"counting_rule": TOKEN.pattern, "per_slide": counts,
            "per_speaker": speakers, "total": total,
            "minutes_at_wpm": {str(wpm): round(total / wpm, 3) for wpm in SPEAKING_RATES},
            "pause_seconds": PAUSE_SECONDS,
            "talk_seconds_at_wpm": {
                str(wpm): round(total * 60 / wpm + PAUSE_SECONDS) for wpm in SPEAKING_RATES
            }}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
