"""이어지는 대화로 말뜻을 제대로 알아듣는지 잰다. 고객 말마다 해야 할 일(금리 · 계산 · 약관 · 웹 · 되묻기 · 거절 …)과 은행이 맞는지 코드가 채점한다. 비용이 든다 (gpt-6-luna).
금리는 가짜 자료, 웹 검색은 가짜 답이라 크레딧을 쓰지 않는다. 대화는 .agent-chats/dialogs (올리지 않음).
  .venv/bin/python eval/dialogs/run.py <rules|api|local> <a|b> [이름]"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(LANGFUSE_ENABLED="0", LANGFUSE_TRACING="0", LANGSMITH_TRACING="false", TRACE_LOG="0", FINLIFE_API_KEY="offline", TAVILY_API_KEY="offline", ANSWER_CACHE="0", LLM_PROVIDER="openai", LLM_ALLOW_EXTERNAL="1",
                  LLM_MODEL="gpt-6-luna", LLM_TEMPERATURE="omit", LLM_DAILY_CALL_LIMIT="0", UNDERSTAND_DAILY_LIMIT="100000", HANDOFF_DB=f"/tmp/dlg{os.getpid()}h.sqlite3", LLM_USAGE_DB=f"/tmp/dlg{os.getpid()}u.sqlite3")


def key():
    """시험에 쓰는 키만 읽는다. 출력하지 않는다."""
    for line in (ROOT / ".env.llm").read_text().splitlines():
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")


def fetch(kind):
    from app import bank_rates as b
    out = []
    for i, name in enumerate(b.BANKS):
        out.append({"fin_co_no": str(i), "fin_prdt_cd": str(i), "kor_co_nm": name, "fin_prdt_nm": f"{name} {b.KINDS[kind][0]}상품", "dcls_month": "202612", "join_deny": "1", "join_member": "누구나", "spcl_cnd": "급여이체", "etc_note": "", "max_limit": None,
                    "options": [{"save_trm": str(t), "months": t, "intr_rate": 2 + i / 100, "intr_rate2": 3 + i / 100, "intr_rate_type_nm": "단리", "rsrv_type_nm": "자유적립식"} for t in (6, 12, 24, 36)]})
    return out


def seen(res):
    """챗봇이 실제로 한 일."""
    t, stop = (res["trace"] or [{}])[0], res["stop_reason"] or ""
    args, status = t.get("args", {}), t.get("status")
    if res["answer"] is None:
        return {"do": "error"}
    if stop == "out_of_scope":
        return {"do": "refuse"}
    if stop.startswith("handoff") or any(x["name"] == "request_handoff" for x in res["trace"]) or "상담 요청" in res["answer"][:80] or "상담원 연결을 원하시" in res["answer"]:
        return {"do": "handoff"}
    if "은행 금리나 예금 해지 이자, 대출" in res["answer"]:
        return {"do": "graph"}
    if t.get("name") == "bank_rates":
        if status == "ok":
            return {"do": "rates", "banks": args["banks"], "exclude": args.get("without") or [], "kinds": args["kinds"] or ["deposit", "savings"], "term": args["term"]}
        return {"do": "ask_bank" if status == "missing_bank" else "calc" if "중도해지 이율" in res["answer"][:60] else "say", "banks": args.get("banks") or []}
    if t.get("name") == "bank_interest":
        return {"do": "calc", "banks": [args["bank"]]}
    if t.get("name") == "web_search":
        return {"do": "ask_bank"} if status == "missing_bank" else {"do": "web", "banks": [args["bank"]] if args.get("bank") else []}
    return {"do": "graph", "tools": [x["name"] for x in res["trace"]]}


TABLES = ("카카오뱅크", "우리은행", "NH농협은행", "신한은행", "케이뱅크", "토스뱅크")


def right(want, got, before=()):
    """before: 바로 앞에 보여 준 은행. '제주은행도'에 앞의 은행까지 함께 보여 주면 맞은 것으로 친다."""
    do, g = want["do"], got["do"]
    if do == "rates":
        banks = set(want.get("banks") or [])
        return (g == "rates" and (banks == set(got["banks"]) or banks and re.search("도|같이|비교", want["say"]) and banks <= set(got["banks"]) <= banks | set(before)) and set(want.get("exclude") or []) == set(got["exclude"])
                and set(want.get("kinds") or []) == set(got["kinds"]) and (not want.get("term") or want["term"] == got["term"]))
    if g in ("rates", "web") and do in ("rates", "web") and re.search("우대|조건", want["say"]) and want.get("banks") and want.get("banks") == got["banks"]:
        return True                                    # 우대 조건은 금리 안내에도 있고 공식 사이트에도 있다
    if do == "calc" and g == "web" and want.get("banks") == got["banks"] and "이율" in want["say"]:
        return want["banks"][0] not in TABLES          # 이율표를 확인하지 못한 은행은 공식 사이트에서 찾는다
    if do == "calc":
        return g == "graph" if want.get("banks") == ["하나은행"] else g == "calc" and want.get("banks") == got.get("banks")
    if do == "web":
        return g == "web" and (want.get("banks") or []) == got["banks"]
    if do == "ask_bank" and g == "graph" and "약관" in want["say"]:
        return True                                    # 은행 없이 약관을 물으면 『하나의 정기예금』 약관이라고 밝히고 답한다
    return g == {"terms": "graph", "chat": "graph"}.get(do, do)


def main():
    mode, which, name = sys.argv[1], sys.argv[2], (sys.argv[3:] or [sys.argv[1]])[0]
    key()
    os.environ["UNDERSTAND"] = "" if mode == "rules" else mode
    if mode == "local":
        os.environ["LOCAL_MODEL_URL"] = os.environ["QWEN4_MODAL"].rstrip("/") + "/v1"
        os.environ["LOCAL_MODEL_KEY"] = json.loads((Path.home() / ".oci/modal_proxy_token").read_text())["Authorization"].removeprefix("Bearer ")
    from app import bank_rates, graph as g, web_answer
    bank_rates.fetch = fetch
    web_answer.answer = lambda wanted, model, today: {"answer": f"{wanted['bank']} 공식 자료에서 찾은 내용이에요. {wanted['question']} 상품마다 조건이 다를 수 있어요.", "evidence": [], "llm": [], "model_calls": 0, "rejected": [],
                                                      "trace": [{"name": "web_search", "args": {"bank": wanted["bank"], "query": wanted["question"]}, "status": "ok", "ms": 0}]}
    dialogs = [json.loads(line) for f in sorted((ROOT / ".agent-chats/dialogs").glob(f"{which}[0-9].txt")) for line in f.read_text().splitlines() if line.startswith('{"turns"')]
    if mode == "local":
        g.understand.get_model = g.understand.get_model.__wrapped__      # 동시에 물어도 모두 Qwen4가 읽게 한다 (운영에서는 한 번에 하나, 바쁘면 API)
    reads, plain = [], getattr(g, "understand", None)
    if plain:
        real = plain.read

        def timed(*a, **k):
            t = time.perf_counter()
            out = real(*a, **k)
            reads.append((time.perf_counter() - t, out is None))
            timed.last[a[0]] = out
            return out
        timed.last, plain.read = {}, timed

    def one(i):
        agent, rows = g.Agent(), []
        for turn in dialogs[i]["turns"]:
            res = agent.ask(turn["say"], f"d{i}")
            got = seen(res)
            rows.append({"want": turn, "got": got, "ok": bool(right(turn, got, next((r["got"].get("banks") or [] for r in reversed(rows) if r["got"].get("banks")), []))), "read": timed.last.get(turn["say"]) if plain else None, "answer": (res["answer"] or res["error"] or "")[:400], "ms": res["ms"]})
        return {"id": f"{which}{i}", "ok": all(r["ok"] for r in rows), "turns": rows}
    with ThreadPoolExecutor(8 if mode == "local" else 10) as pool:
        out = list(pool.map(one, range(len(dialogs))))
    (ROOT / "eval/dialogs/runs").mkdir(exist_ok=True)
    (ROOT / f"eval/dialogs/runs/{which}_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    turns = [r for d in out for r in d["turns"]]
    refused = [r for r in turns if r["got"]["do"] == "refuse" and r["want"]["do"] not in ("refuse", "chat")]
    spent = sorted(t for t, _ in reads) or [0]
    print(f"{name}: 대화 {sum(d['ok'] for d in out)}/{len(out)}, 말 {sum(r['ok'] for r in turns)}/{len(turns)}, 은행 질문 거절 {len(refused)}, 말뜻 읽기 중앙값 {spent[len(spent) // 2]:.1f}초 p95 {spent[int(len(spent) * .95)]:.1f}초 실패 {sum(f for _, f in reads)}")


if __name__ == "__main__":
    main()
