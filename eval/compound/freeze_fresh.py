"""Gemini가 약관만 보고 만든 새 문항 50개를 검산하고 고정한다. 결과를 본 뒤에는 문항과 정답을 바꾸지 않는다(고정값: questions_fresh.sha256).
실행(레포 루트): .venv/bin/python eval/compound/freeze_fresh.py <Gemini가 쓴 글>"""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from app.tools.interest import calc_interest  # noqa: E402
from build import interest  # noqa: E402

chunks = {json.loads(line)["chunk_id"]: json.loads(line)["text"] for line in (HERE.parents[1] / "rag/chunks/chunks.jsonl").read_text(encoding="utf-8").splitlines()}
rows = [json.loads(line.strip()) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip().startswith("{")]
assert [r["id"] for r in rows] == [f"F{i:02}" for i in range(1, 51)]
assert collections.Counter(r["level"] for r in rows) == {"L1": 15, "L2": 15, "L3": 12, "H": 8}
odd = []
for r in rows:
    r["today"] = "2026-12-28"
    for p in r["parts"]:
        if p["kind"] == "calc":
            a = p["args"]
            won, rate = interest(a["principal"], a["start"], a["maturity"], a["end"], a["base_rate"])
            app = calc_interest(a["principal"], a["start"], a["maturity"], a["end"], a["base_rate"])
            assert (app["status"], app["interest_krw"]) == ("ok", won), (r["id"], app, won)
            p["interest_krw"], p["rate_pct"] = won, f"{rate / 1000:.3f}"
        elif p["kind"] == "rule":
            if p["clause"] not in chunks:
                odd.append((r["id"], p["clause"], "조항 이름 없음"))
            else:
                squash = lambda t: re.sub(r"[\s·ㆍ,“”\"']", "", t)  # noqa: E731
                miss = [n for n in re.findall(r"\d+(?:\.\d+)?(?:%|영업일|개월|일|년|회|억원|원)", squash(p["answer"])) if n not in squash(chunks[p["clause"]])]
                if miss:
                    odd.append((r["id"], p["clause"], miss, p["answer"][:70]))
out = json.dumps(rows, ensure_ascii=False, indent=1) + "\n"
(HERE / "questions_fresh.json").write_text(out, encoding="utf-8")
(HERE / "questions_fresh.sha256").write_text(hashlib.sha256(out.encode()).hexdigest() + "\n")
print(len(rows), "문항, 하위 질문", sum(len(r["parts"]) for r in rows), collections.Counter(p["kind"] for r in rows for p in r["parts"]))
print("원문과 다시 볼 것:", *odd, sep="\n  ")
