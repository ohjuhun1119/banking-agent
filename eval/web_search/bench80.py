"""새 질문 80개를 네 가지 방식으로 한 번씩 묻는다. 비용과 크레딧이 든다. 실행(레포 루트):
  .venv/bin/python eval/web_search/bench80.py read          # 말뜻 읽기(gpt-6-luna)를 한 번 하고 네 방식이 함께 쓴다
  .venv/bin/python eval/web_search/bench80.py <방식> [번호 …]  # none 고치기 전, again (가)만, pages (나)만, both (가)+(나)
(가) 답이 없으면 검색어를 바꿔 다시 찾기. (나) 은행 페이지 목록과, 유효기간이 끝난 설명서를 밝히고 쓰기. 지금 코드에서 기능을 끄고 켜서 비교한다.
같은 은행 · 검색어의 결과와 은행 페이지는 파일에 두고 네 방식이 함께 쓴다 (같은 자료로 비교하고 크레딧을 아낀다). 그때 걸린 시간은 답변 시간에 더한다.
키는 .env.llm에서 읽고 출력하지 않는다. 답과 자료 원문은 runs/에 남긴다 (올리지 않는다)."""
import contextvars, hashlib, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ARM, ROOT = sys.argv[1], Path(__file__).resolve().parents[2]
ONLY = set(map(int, sys.argv[2].split(","))) if len(sys.argv) > 2 else set(range(1, 81))
sys.argv = ["bench80", "700"]
sys.path[:0] = [str(ROOT), str(ROOT / "eval/web_search")]
import bench40 as old                                    # 환경변수와 키
os.environ.update(UNDERSTAND="api", ANSWER_CACHE="0", LOCAL_MODEL_URL="", LLM_DAILY_CALL_LIMIT="700", UNDERSTAND_DAILY_LIMIT="700")
SAVED, CAP = ROOT / "eval/web_search/runs/jan80_cache", 760
SAVED.mkdir(parents=True, exist_ok=True)
from app import bank_rates, graph as g, understand as u, usage, web_answer
from app.tools import bank_pages as b, web_search as w
bank_rates.fetch = lambda kind: (_ for _ in ()).throw(OSError("offline"))
given, late = contextvars.ContextVar("given"), contextvars.ContextVar("late")
def kept(kind, key, make):
    f = SAVED / f"{kind}_{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"
    if f.exists():
        d = json.loads(f.read_text())
        late.get([0])[0] += d["s"]
        return d["v"]
    if kind == "search" and len(list(SAVED.glob("search_*"))) >= CAP:
        raise OSError("credit cap")
    t = time.time(); v = make()
    if v is not None:
        f.write_text(json.dumps({"key": key, "s": time.time() - t, "v": v}, ensure_ascii=False))
    return v
fetch, page = w.fetch, b.read
w.fetch = lambda bank, query: kept("search", f"{bank}|{query}", lambda: fetch(bank, query))
b.read = lambda url: kept("page", url, lambda: page(url))
real_read = u.read
def read(question, messages, memory, model=None):
    return kept("read", question, lambda: real_read(question, messages, memory, model))
u.read = read
if ARM in ("none", "again"):
    b.CATALOG = []
if ARM in ("none", "pages"):                             # 답이 없다는 답 뒤의 다시 찾기만 끈다 (주소 안내는 그대로)
    nf = w.not_found
    w.not_found = lambda said: sys._getframe(1).f_code.co_name != "answer" and nf(said)
real = w.web_search
def recorded(bank, query, today, allow, sources, joined, joining):
    out = real(bank, query, today, allow, sources, joined, joining or ARM in ("none", "again"))
    given.get().append({"query": query, **out}); return out
w.web_search = recorded
if __name__ == "__main__":
    qs = json.loads((ROOT / "eval/web_search/questions_jan80.json").read_text())
    todo = [(n, x) for n, x in enumerate(qs, 1) if n in ONLY]
    if ARM == "read":
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda a: read(a[1]["q"], [], None), todo))
        print("읽음", sum(x is not None for x in got), "/", len(got)); sys.exit()
    agent = g.Agent()
    def one(n, x):
        given.set([]); late.set([0]); t = time.time(); r = agent.ask(x["q"], f"{ARM}{n}")
        s = time.time() - t + late.get()[0]
        print(n, round(s, 1), [v["status"] for v in given.get()], r["stop_reason"], bool(r["answer"]), flush=True)
        return {"n": n, **x, "answer": r["answer"], "error": r["error"], "stop": r["stop_reason"], "calls": r["model_calls"], "s": round(s, 1), "searches": given.get(), "trace": r["trace"],
                "evidence": r["evidence"], "rejected": r["rejected_replies"], "llm": r["llm"]}
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(lambda a: contextvars.copy_context().run(one, *a), todo))
    out = ROOT / f"eval/web_search/runs/jan80_{ARM}{'_part' if len(ONLY) < 80 else ''}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(ARM, "답", sum(bool(r["answer"]) for r in rows), "검색 파일", len(list(SAVED.glob("search_*"))), "모델 호출", sum(r["calls"] for r in rows), old.credits())
