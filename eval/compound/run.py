"""복합 질문 40문항을 모델마다 잰다. 앱 코드는 고치지 않고, 모델 연결은 eval/qwen4_compare/bench46.py의 것을 쓴다(지침 없음). 실행(레포 루트):
  .venv/bin/python eval/compound/run.py all [반복 수] [모델 …]   모든 모델을 1번씩, 또는 고른 모델만 (다른 측정이 돌고 있으면 끝날 때까지 기다린다. 끝난 실행은 건너뛴다). gpt-6-luna는 비용이 든다
  .venv/bin/python eval/compound/run.py report    저장된 답을 다시 채점해 보고서만
실행 하나마다 새 프로세스를 띄운다: 한 모델이 고장 나도 나머지는 계속 잰다. 결과: runs/<모델>_<번호>.json, report.md"""
import collections
import fcntl
import json
import os
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / "runs"
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "eval/qwen4_compare")]
from grade import answered  # noqa: E402

CODE = "79c0b75"                                      # 이 커밋의 챗봇 코드로만 잰다. 고치기 전 결과(2ffdaf3)는 runs_before/
ORDER = ("qwen4-4bit", "gpt-6-luna", "gemma4-4bit", "qwen2.5-7b", "inkling2-3bit", "inkling2-4bit")      # 가장 느린 것은 맨 뒤
NAMES = {"qwen4-4bit": "Qwen4 4비트", "gpt-6-luna": "gpt-6-luna (API)", "gemma4-4bit": "Gemma 4 4비트", "qwen2.5-7b": "qwen2.5:7b (Ollama)", "inkling2-3bit": "Inkling 2 Mini 3비트", "inkling2-4bit": "Inkling 2 Mini 4비트"}
KEEP = ("answer", "error", "stop_reason", "ms", "model_calls", "tool_calls", "rejected_replies", "llm")
LEVELS = {"L1": "질문 2개", "L2": "질문 3개", "L3": "질문 4개 이상", "H": "어려운 질문"}
KINDS = {"calc": "이자 계산", "rate": "구간 금리", "rule": "약관", "ask": "되묻기", "scope": "범위 밖 거절", "handoff": "상담 저장", "compare": "비교", "not_early": "만기 지남"}


def ask_all(agent, questions, log=print):
    rows = []
    for q in questions:
        t0 = time.time()
        try:
            res = agent.ask(q["question"], f"compound-{q['id']}", today=q["today"])
        except Exception as e:                        # 이 문항만 실패로 남긴다
            res = {"answer": None, "error": f"{type(e).__name__}: {e}"}
        kept = {k: res.get(k) for k in KEEP} | {"ms": round((time.time() - t0) * 1000), "tools": [[t["name"], t["status"], t.get("forced_kind")] for t in res.get("trace") or []]}
        rows.append({"id": q["id"], "res": kept})
        ok = [answered(p, kept["answer"] or "", kept) for p in q["parts"]]
        log(f"{time.strftime('%H:%M:%S')} {q['id']} {q['level']} {sum(ok)}/{len(ok)} ({kept['ms'] / 1000:.0f}초)", flush=True)
    return rows


def one(name, number):
    import bench46 as b46
    b = b46.b
    if subprocess.run(["git", "diff", "--quiet", CODE, "--", "app", "rag"], cwd=ROOT).returncode:
        sys.exit(f"챗봇 코드가 {CODE}와 다르다. 같은 코드로 재야 비교할 수 있다.")
    os.environ["LLM_USAGE_DB"] = os.path.join(tempfile.mkdtemp(), "usage.sqlite3")
    os.environ["LANGFUSE_ENABLED"] = "0"
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    meta = {"model": name, "code": CODE, "started": time.strftime("%Y-%m-%d %H:%M"), "power": b.sh("pmset", "-g", "batt").split("\n")[0]}
    mem = proc = None
    try:
        if name == b46.API:
            agent = b46.api_agent()
            os.environ["LLM_DAILY_CALL_LIMIT"] = "500"      # 한 번 재는 데 쓰는 호출의 안전 상한
        else:
            mem = b.Memory()
            mem.start()
            if name == "qwen2.5-7b":
                os.environ.update(LLM_PROVIDER="ollama", TOOL_MODEL="qwen2.5:7b")
                from app.graph import Agent
                agent = Agent()
            else:
                proc, meta["load_sec"] = b.start_server(*b.MODELS[name]) if name in b.MODELS else b46.start_installed(name)
                agent = b46.local_agent(b46.LOCAL[name])
        rows = ask_all(agent, questions)
    finally:
        if mem:
            mem.stop.set()
            mem.join()
        if proc:
            b.stop_server(proc)
    if mem:
        meta.update(peak_mem_mb=round(mem.peak), peak_swap_mb=round(mem.swap))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M")
    path = RUNS / f"{name}_{number}.json"
    path.with_suffix(".tmp").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    path.with_suffix(".tmp").rename(path)


def score(run, questions):
    """[(문항, [하위 질문별 정답 여부], 걸린 초)]"""
    res = {r["id"]: r["res"] for r in run["rows"]}
    return [(q, [answered(p, res[q["id"]]["answer"] or "", res[q["id"]]) for p in q["parts"]], res[q["id"]]["ms"] / 1000) for q in questions]


def report(folder=RUNS, out="report.md"):
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    runs = {n: [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{n}_[0-9].json"))] for n in NAMES}
    runs = {n: v for n, v in runs.items() if v}
    scored = {n: [score(r, questions) for r in v] for n, v in runs.items()}

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(n) for n in runs) + " |"

    def each(fn):
        return lambda n: " · ".join(fn(s) for s in scored[n])

    def share(pick):
        def fn(s):
            got = [ok for q, oks, _ in s for p, ok in zip(q["parts"], oks) if pick(q, p)]
            return f"{sum(got)}/{len(got)} ({sum(got) / len(got):.0%})"
        return each(fn)

    head = ["| 지표 | " + " | ".join(NAMES[n] for n in runs) + " |", "| --- |" + " --- |" * len(runs)]

    def whole(lv):
        def fn(s):
            got = [all(oks) for q, oks, _ in s if q["level"] == lv or not lv]
            return f"{sum(got)}/{len(got)} ({sum(got) / len(got):.0%})"
        return each(fn)

    lines = ["# 복합 질문 40문항 모델 비교 (지침 없음)", "", "값은 실행별(1 · 2 · 3번째). 채점은 낱말 규칙(`grade.py`)이라, 틀렸다고 나온 답은 직접 읽고 확인해야 한다.", "",
             "## 하위 질문: 40문항에 든 질문 122개를 하나씩 센 것", "", *head, row("**전체**", share(lambda q, p: True)),
             *(row(LEVELS[lv], share(lambda q, p, lv=lv: q["level"] == lv)) for lv in ("L1", "L2", "L3", "H")),
             *(row(label, share(lambda q, p, k=k: p["kind"] == k)) for k, label in KINDS.items()), "",
             "## 문항: 안에 든 질문을 모두 맞혀야 1개로 센 것", "", *head, row("**전체**", whole("")), *(row(LEVELS[lv], whole(lv)) for lv in ("L1", "L2", "L3", "H")), "",
             "## 시간과 안정성", "", *head,
             *(row(f"답변 시간 중앙값(초) {LEVELS.get(lv, '전체')}", each(lambda s, lv=lv: f"{st.median(t for q, _, t in s if q['level'] == lv or not lv):.1f}")) for lv in ("", "L1", "L2", "L3", "H")),
             row("가장 오래 걸린 답(초)", each(lambda s: f"{max(t for _, _, t in s):.0f}")),
             row("답하지 못한 문항", lambda n: " · ".join(str(sum(r["res"]["answer"] is None for r in v["rows"])) for v in runs[n])),
             row("점검에 걸려 버린 답(건)", lambda n: " · ".join(str(sum(len(r["res"]["rejected_replies"] or []) for r in v["rows"])) for v in runs[n])),
             row("모델 호출 수", lambda n: " · ".join(str(sum(r["res"]["model_calls"] or 0 for r in v["rows"])) for v in runs[n])), "", "## 자주 틀린 하위 질문 (모든 실행)", ""]
    missed = collections.Counter((q["id"], f"{i}번 {p.get('topic') or p.get('about') or KINDS[p['kind']]}") for s in scored.values() for run in s for q, oks, _ in run
                                 for i, (p, ok) in enumerate(zip(q["parts"], oks), 1) if not ok)
    total = sum(len(s) for s in scored.values())
    lines += [f"- {i} {what}: {n}/{total}" for (i, what), n in missed.most_common(25)]
    (HERE / out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(mode, *args):      # all [반복 수] [모델 …]
    RUNS.mkdir(exist_ok=True)
    if mode == "one":
        return one(args[0], int(args[1]))
    if mode == "all":
        repeat, names = int(args[0]) if args else 1, args[1:] or ORDER
        with open(ROOT.parent / "qwen4-bench/.measure.lock", "w") as lock:
            print("다른 측정이 끝나길 기다린다", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            jobs = [(n, i) for i in range(1, repeat + 1) for n in names]
            for name, i in jobs:
                if not (RUNS / f"{name}_{i}.json").exists():
                    print(f"=== {time.strftime('%m-%d %H:%M')} {name} {i}번째", flush=True)
                    code = subprocess.run([sys.executable, "-u", __file__, "one", name, str(i)], cwd=ROOT).returncode
                    print(f"=== {name} {i}번째 {'끝' if code == 0 else f'실패({code})'}", flush=True)
    report()


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["report"]))
