"""추천 질문을 모두 눌러 본다: 대화 20개를 만들고, 나온 추천 질문을 그 대화에 이어서 하나씩 묻는다. API 비용이 든다. 실행(레포 루트):
  .venv/bin/python eval/suggest/run.py [저장할 이름]
금리와 웹 검색은 가짜라 크레딧을 쓰지 않는다. 키는 .env.llm에서 읽고 출력하지 않는다. 답 원문은 runs/에 남긴다 (약관 문장이 있어 올리지 않는다)."""
import json, os, re, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
KEY = re.search(r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*[\"']?([^\"'\s#]+)", (ROOT / ".env.llm").read_text(encoding="utf-8"), re.M).group(1)
tmp = tempfile.mkdtemp()
os.environ.update(OPENAI_API_KEY=KEY, TAVILY_API_KEY="offline", FINLIFE_API_KEY="offline", LLM_PROVIDER="openai", LLM_MODEL="gpt-6-luna", LLM_ALLOW_EXTERNAL="1", LLM_TEMPERATURE="omit", LOCAL_MODEL_URL="",
                  TRACE_LOG="0", LANGFUSE_TRACING="0", LANGSMITH_TRACING="false", HANDOFF_DB=f"{tmp}/h.sqlite3", LLM_USAGE_DB=f"{tmp}/u.sqlite3", LLM_DAILY_CALL_LIMIT="350")
TALKS = [["중도해지하면 이자는 어떻게 계산돼요?"], ["일부해지는 몇 번까지 할 수 있어요?"], ["세금이 붙나요?"], ["예금자보호가 되나요?"], ["만기 지나고 안 찾으면 이자가 어떻게 돼요?"],
         ["하나은행에 1,000만원을 2026년 3월 2일에 1년 만기로 넣었어요. 기본금리는 연 3%예요. 오늘 해지하면 이자가 얼마예요?"], ["가입한 지 두 달인데 해지하면 이자가 어떻게 돼요?"], ["통장을 잃어버렸어요. 어떻게 해야 해요?"],
         ["예금이 압류되면 어떻게 돼요?"], ["이 예금으로 담보대출도 되나요?"], ["자동으로 재예치되나요?"], ["비밀번호를 바꾸려면 어떻게 해요?"], ["중도해지 수수료가 있어요?"], ["가입할 수 있는 최소 금액이 얼마예요?"],
         ["중도해지하면 이자는 어떻게 계산돼요?", "일부만 찾을 수도 있어요?"], ["카카오뱅크 적금 금리 알려 주세요"], ["카카오뱅크 예금 1,000만원을 2026년 6월 1일에 1년 만기, 금리 연 3%로 가입했는데 오늘 해지하면 이자 얼마예요?"], ["오늘 저녁 메뉴 추천해 주세요"]]
# 웹에서 찾은 답 뒤: 크레딧을 쓰지 않게 답을 넣어 둔다
WEB = [("카카오뱅크 적금은 중간에 일부만 찾을 수 있어요?", "카카오뱅크 자유적금은 긴급출금으로 일부를 찾을 수 있고 횟수에 제한이 있어요 [자료 1].\n\n상품마다 조건이 다를 수 있어요.", "카카오뱅크"),
       ("신한은행 신용대출 서류는 뭐가 필요해요?", "재직증명서와 소득을 확인할 서류가 필요해요 [자료 1].\n\n상품마다 조건이 다를 수 있어요.", "신한은행")]

if __name__ == "__main__":
    from langchain_core.messages import AIMessage, HumanMessage
    from app import bank_rates, graph as g, suggest, tool_calling as tc, usage
    from app.tools import web_search as w
    bank_rates.fetch = lambda kind: (_ for _ in ()).throw(OSError("offline"))
    w.web_search = lambda *a: {"status": "not_found", "results": []}
    agent = g.Agent()
    def talk(n):
        sid, say = f"t{n}", None
        cfg = {"configurable": {"thread_id": sid}}
        if n < len(TALKS):
            for q in TALKS[n]:
                say = agent.ask(q, sid)["answer"]
        else:
            q, say, bank = WEB[n - len(TALKS)]
            agent.graph.update_state(cfg, {"messages": [HumanMessage(q), AIMessage(content=say)], "rate": {"banks": [bank], "web": {"bank": bank, "question": q}}}, as_node="evidence")
        messages, memory = agent.talk(sid)
        made = []
        t = time.perf_counter(); items = _run(messages, memory, made); s = round(time.perf_counter() - t, 2)
        values = agent.graph.get_state(cfg).values
        taps = []
        for k, item in enumerate(items):
            c2 = {"configurable": {"thread_id": f"{sid}-{k}"}}
            agent.graph.update_state(c2, {x: values[x] for x in ("messages", "rate", "confirmed") if values.get(x)}, as_node="evidence")
            r = agent.ask(item, f"{sid}-{k}")
            taps.append({"q": item, "ai": item in made, "answer": r["answer"], "error": r["error"], "stop": r["stop_reason"], "tools": [[x["name"], x["status"]] for x in r["trace"]], "ms": r["ms"], "rejected": [x["problem"] for x in r["rejected_replies"]]})
        print(n, (TALKS + [[x[0]] for x in WEB])[n][-1][:30], "|", s, "초 |", len(made), "개 중", len(items), flush=True)
        return {"n": n, "asked": (TALKS + [[x[0]] for x in WEB])[n], "answer": say, "made": made, "items": items, "s": s, "taps": taps}
    def _run(messages, memory, made):
        class Model:                                          # 만든 질문을 모두 적어 둔다. 부르는 방법은 운영과 같다
            def invoke(self, m):
                out = tc.get_plain_model(suggest.TIMEOUT).invoke(m)
                made.extend(re.sub(r"^\s*(?:[-*•·]|\d+[.)])\s*", "", x).strip(" \"'“”") for x in str(out.content).splitlines() if x.strip())
                return out
        return suggest.suggest(messages, memory, model=Model())
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(talk, range(len(TALKS) + len(WEB))))
    out = ROOT / "eval/suggest/runs"; out.mkdir(exist_ok=True)
    (out / f"{(sys.argv[1:] or ['luna_1'])[0]}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    ts = sorted(r["s"] for r in rows if r["made"])
    print("추천", sum(len(r["items"]) for r in rows), "AI가 만든 것", sum(t["ai"] for r in rows for t in r["taps"]), "시간 중앙값", ts[len(ts) // 2], "최대", ts[-1], "답변 호출", usage.used())
