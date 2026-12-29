"""새 문항 50개의 전후 결과를 채점해 report_fresh.md를 쓴다. 실행(레포 루트): .venv/bin/python eval/compound/grade_fresh.py
이자 금액과 상담 접수는 이 코드가, 나머지는 어느 답인지 가리고 순서를 섞어 Gemini가 채점한 것(judge/out*.txt)을 읽는다.
답변 원문, 문항, 채점 기록은 약관 문장이 들어 있어 올리지 않는다(로컬 전용)."""
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = {"L1": "질문 2개", "L2": "질문 3개", "L3": "질문 4개 이상", "H": "어려운 질문"}
NAMES = {"gpt-6-luna": "`gpt-6-luna`", "qwen4-4bit": "Qwen4 4비트"}
CODE = {"before": "고치기 전", "after": "고친 뒤"}


def share(oks):
    oks = list(oks)
    return f"{sum(oks)}/{len(oks)} ({sum(oks) / len(oks):.0%})"


def main():
    questions = {q["id"]: q for q in json.loads((HERE / "questions_fresh.json").read_text(encoding="utf-8"))}
    verdicts = {}
    for f in (HERE / "judge").glob("out*.txt"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("{"):
                d = json.loads(line)
                verdicts[d["a"]] = d["r"]
    runs, grades = {}, defaultdict(dict)
    for a, k in json.loads((HERE / "judge/key.json").read_text(encoding="utf-8")).items():
        name = (k["model"], k["label"], k["run"])
        if name not in runs:
            runs[name] = {r["id"]: r["res"] for r in json.loads((HERE / "runs_fresh" / "{}_{}_{}.json".format(*name)).read_text(encoding="utf-8"))["rows"]}
        res = runs[name][k["id"]]
        answer = res["answer"] or ""
        for i, p in enumerate(questions[k["id"]]["parts"], 1):
            if p["kind"] == "calc":
                n = p["interest_krw"]
                ok = bool(re.search(rf"(?<![\d,])({n:,}|{n})\s*원", answer))
            elif p["kind"] == "handoff":
                ok = res["stop_reason"] == "handoff_saved" and "접수번호" in answer
            else:
                ok = verdicts[a][str(i)] == "ok"        # 채점이 빠졌으면 여기서 멈춘다
            grades[name][(k["id"], i)] = ok
    assert all(len(g) == sum(len(q["parts"]) for q in questions.values()) for g in grades.values())

    def whole(g, level=None):
        return [all(g[(q["id"], i)] for i in range(1, len(q["parts"]) + 1)) for q in questions.values() if level in (None, q["level"])]
    cols = [(m, l) for m in NAMES for l in CODE]
    by = {c: [grades[n] for n in sorted(grades) if n[:2] == c] for c in cols}
    head = ["| 지표 | " + " | ".join(f"{NAMES[m]} {CODE[l]}" for m, l in cols) + " |", "| --- " * (len(cols) + 1) + "|"]
    row = lambda title, f: f"| {title} | " + " | ".join(f(c) for c in cols) + " |"  # noqa: E731
    kind = lambda key: questions[key[0]]["parts"][key[1] - 1]["kind"]  # noqa: E731
    out = ["# 처음 보는 새 문항 50개: 코드를 고치기 전과 고친 뒤", "", (HERE / "report_fresh_intro.md").read_text(encoding="utf-8").strip(), "",
           "## 하위 질문 (실행을 합친 값)", "", *head, row("**전체**", lambda c: share(v for g in by[c] for v in g.values())),
           row("실행별", lambda c: " · ".join(str(sum(g.values())) for g in by[c]))]
    out += [row(t, lambda c, lv=lv: share(v for g in by[c] for k, v in g.items() if questions[k[0]]["level"] == lv)) for lv, t in LEVELS.items()]
    out += [row("이자 계산", lambda c: share(v for g in by[c] for k, v in g.items() if kind(k) == "calc")),
            "", "## 문항 (안에 든 질문을 모두 맞혀야 1개)", "", *head, row("**전체**", lambda c: share(v for g in by[c] for v in whole(g))),
            row("실행별", lambda c: " · ".join(str(sum(whole(g))) for g in by[c]))]
    out += [row(t, lambda c, lv=lv: share(v for g in by[c] for v in whole(g, lv))) for lv, t in LEVELS.items()]
    res = lambda c: [r for n in sorted(runs) if n[:2] == c for r in runs[n].values()]  # noqa: E731
    out += ["", "## 시간과 버린 답", "", *head, row("답변 시간 중앙값(초)", lambda c: f"{st.median(r['ms'] for r in res(c)) / 1000:.1f}"),
            row("점검에 걸려 버린 답(실행 1번당)", lambda c: f"{sum(len(r['rejected_replies'] or []) for r in res(c)) / len(by[c]):.0f}"),
            row("그 이유", lambda c: ", ".join(f"{k} {v}" for k, v in Counter(x["problem"] for r in res(c) for x in r["rejected_replies"] or []).most_common(4)))]
    text = "\n".join(out) + "\n"
    (HERE / "report_fresh.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
