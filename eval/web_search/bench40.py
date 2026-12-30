"""새 질문 40개를 실제 챗봇 경로(app/web_answer.py)와 gpt-6-luna, Tavily로 한 번 묻는다. 비용과 크레딧이 든다. 실행(레포 루트):
  .venv/bin/python eval/web_search/bench40.py [이번에 쓸 최대 크레딧] [다시 물을 번호 2,21 ...]
키는 .env.llm에서 읽고 출력하지 않는다. 답과 자료 원문은 runs/에 남긴다 (올리지 않는다)."""
import contextvars, json, os, re, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
def key(name):
    return re.search(rf"^\s*(?:export\s+)?{name}\s*=\s*[\"']?([^\"'\s#]+)", (ROOT / ".env.llm").read_text(encoding="utf-8"), re.M).group(1)
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 95
tmp = tempfile.mkdtemp()
os.environ.update({n: key(n) for n in ("OPENAI_API_KEY", "TAVILY_API_KEY")}, LLM_PROVIDER="openai", LLM_MODEL="gpt-6-luna", LLM_ALLOW_EXTERNAL="1", LLM_TEMPERATURE="omit", FINLIFE_API_KEY="offline", LOCAL_MODEL_URL="",
                  TRACE_LOG="0", LANGFUSE_TRACING="0", LANGSMITH_TRACING="false", HANDOFF_DB=f"{tmp}/h.sqlite3", LLM_USAGE_DB=f"{tmp}/u.sqlite3", WEB_SEARCH_DAILY_LIMIT=str(CAP), LLM_DAILY_CALL_LIMIT="250")
def credits():
    with urllib.request.urlopen(urllib.request.Request("https://api.tavily.com/usage", headers={"Authorization": "Bearer " + os.environ["TAVILY_API_KEY"]}), timeout=20) as r:
        d = json.load(r)
    return {k: (d.get("account") or {}).get(k) for k in ("plan_usage", "plan_limit")}
if __name__ == "__main__":
    print("크레딧", credits(), flush=True)
    if CAP == 0: sys.exit()
    from app import bank_rates, graph as g
    from app.tools import web_search as w
    bank_rates.fetch = lambda kind: (_ for _ in ()).throw(OSError("offline"))
    given, real = contextvars.ContextVar("given"), w.web_search
    def recorded(*a):
        out = real(*a); given.get().append({"query": a[1], **out}); return out
    w.web_search = recorded
    agent = g.Agent()
    def one(n, x):
        given.set([]); t = time.time(); r = agent.ask(x["q"], f"j{n}")
        row = {"n": n, **x, "answer": r["answer"], "error": r["error"], "stop": r["stop_reason"], "calls": r["model_calls"], "s": round(time.time() - t, 1), "searches": given.get(),
               "trace": r["trace"], "evidence": r["evidence"], "rejected": r["rejected_replies"], "llm": r["llm"]}
        print(n, x["bank"], x["topic"], row["s"], [s["status"] for s in row["searches"]], r["stop_reason"], bool(r["answer"]), flush=True); return row
    qs = json.loads((ROOT / "eval/web_search/questions_jan40.json").read_text())
    only = set(map(int, sys.argv[2].split(","))) if len(sys.argv) > 2 else set(range(1, 41))
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda a: contextvars.copy_context().run(one, *a), [(n, x) for n, x in enumerate(qs, 1) if n in only]))
    (ROOT / "eval/web_search/runs" / ("jan40_again.json" if len(sys.argv) > 2 else "jan40.json")).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    from app import usage
    print("센 검색", CAP and usage._connect().execute("select sum(calls) from usage_search").fetchone(), "모델 호출", sum(r["calls"] for r in rows), "크레딧", credits())
