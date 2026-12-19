"""Split the deep-research report into one slim card per algorithm (saves agent tokens).

Run: python docs/algo_cards/_split_cards.py
Drops fields that are not needed to write code (references, expected_gain, reference_code).
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).parent
REPORT = HERE.parent / "Algorithms Improvements and Study guide" / "mwi_lab_deep_research_report.md"
DROP = {"key_references", "reference_code", "expected_gain", "question_answered", "priority", "effort"}

text = REPORT.read_text(encoding="utf-8")
blocks = re.findall(r"```yaml\n(.*?)```", text, flags=re.S)
index = []
for block in blocks:
    for card in re.split(r"\n(?=- action:)", block.strip()):
        m = re.search(r"proposed_algorithm_id:\s*(\S+)", card)
        if not m:
            continue
        cid = m.group(1)
        out, skip = [], False
        for line in card.splitlines():
            key = re.match(r"^\s{0,2}-?\s*([a-z_]+):", line)
            top = re.match(r"^(- |  )([a-z_]+):", line)
            if top:
                skip = top.group(2) in DROP
            if not skip:
                out.append(line)
        (HERE / f"{cid}.yaml").write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
        g = lambda k: (re.search(rf"\n?\s*-?\s*{k}:\s*(.*)", card) or [None, ""])[1].strip()
        index.append(f"{cid}|{g('action')}|{g('improves')}|{g('input_lane')}|{g('role')}|{g('kind')}")
(HERE / "_index.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
print(len(index), "cards written")
