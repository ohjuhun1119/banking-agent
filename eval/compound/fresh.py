"""처음 보는 새 문항 50개로 고치기 전(2ffdaf3)과 고친 뒤(79c0b75)의 챗봇 코드를 잰다. 실행(레포 루트):
  .venv/bin/python eval/compound/fresh.py all <반복 수> <모델 …>     모델마다 두 코드를 번갈아 (gpt-6-luna는 비용이 든다). 끝난 것은 건너뛴다
고치기 전 코드는 옆 폴더에 꺼내 둔다: git worktree add --detach ../banking-agent-before 2ffdaf3 (색인은 rag/ 아래를 이 레포로 이어 준다)
실행 하나마다 새 프로세스를 띄우고, 그 폴더의 app/을 쓴다. 결과: runs_fresh/<모델>_<before|after>_<번호>.json"""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "runs_fresh"
CODES = {"before": (ROOT.parent / "banking-agent-before", "2ffdaf3"), "after": (ROOT, "79c0b75")}
KEEP = ("answer", "error", "stop_reason", "model_calls", "tool_calls", "rejected_replies", "llm")


def one(model, label, number="1"):
    root, code = CODES[label]
    sys.path[:0] = [str(ROOT / "eval/qwen4_compare")]
    import bench46 as b46
    b = b46.b
    sys.path[:] = [str(root)] + [p for p in sys.path if p != str(ROOT)]      # app/은 재려는 코드의 폴더에서 읽는다
    if subprocess.run(["git", "diff", "--quiet", code, "--", "app"], cwd=root).returncode:
        sys.exit(f"{root}의 챗봇 코드가 {code}와 다르다.")
    frozen = (HERE / "questions_fresh.json").read_bytes()
    assert hashlib.sha256(frozen).hexdigest() == (HERE / "questions_fresh.sha256").read_text().strip(), "고정한 문항이 바뀌었다"
    os.environ.update(LLM_USAGE_DB=os.path.join(tempfile.mkdtemp(), "usage.sqlite3"), LANGFUSE_ENABLED="0", TRACE_LOG="0")
    mem = proc = None
    meta = {"model": model, "code": code, "started": time.strftime("%Y-%m-%d %H:%M"), "power": b.sh("pmset", "-g", "batt").split("\n")[0]}
    try:
        if model == b46.API:
            agent = b46.api_agent()
            os.environ["LLM_DAILY_CALL_LIMIT"] = "600"
        else:
            mem = b.Memory()
            mem.start()
            proc, meta["load_sec"] = b.start_server(*b.MODELS[model])
            agent = b46.local_agent(b46.LOCAL[model])
        import app.graph
        assert Path(app.graph.__file__).resolve().parents[1] == root.resolve(), app.graph.__file__
        rows = []
        for q in json.loads(frozen):
            t0 = time.time()
            try:
                res = agent.ask(q["question"], f"fresh-{q['id']}", today=q["today"])
            except Exception as e:
                res = {"answer": None, "error": f"{type(e).__name__}: {e}"}
            ms = round((time.time() - t0) * 1000)
            rows.append({"id": q["id"], "res": {k: res.get(k) for k in KEEP} | {"ms": ms, "tools": [[t["name"], t["status"], t.get("forced_kind")] for t in res.get("trace") or []]}})
            print(time.strftime("%H:%M:%S"), q["id"], q["level"], f"{ms / 1000:.0f}초", "답 없음" if not res.get("answer") else "", flush=True)
    finally:
        if mem:
            mem.stop.set()
            mem.join()
        if proc:
            b.stop_server(proc)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M")
    path = OUT / f"{model}_{label}_{number}.json"
    path.with_suffix(".tmp").write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    path.with_suffix(".tmp").rename(path)


def main(mode, *args):
    OUT.mkdir(exist_ok=True)
    if mode == "one":
        return one(*args)
    with open(ROOT.parent / "qwen4-bench/.measure.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for number in range(1, int(args[0]) + 1):
            for model in args[1:]:
                for label in CODES if number % 2 else reversed(CODES):      # 순서가 한쪽에 유리하지 않게 번갈아 바꾼다
                    if not (OUT / f"{model}_{label}_{number}.json").exists():
                        print(f"=== {time.strftime('%m-%d %H:%M')} {model} {label} {number}번째", flush=True)
                        code = subprocess.run([sys.executable, "-u", __file__, "one", model, label, str(number)], cwd=CODES[label][0]).returncode
                        print(f"=== {model} {label} {number}번째 {'끝' if code == 0 else f'실패({code})'}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
