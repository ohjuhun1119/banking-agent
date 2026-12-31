"""모델 나눠 쓰기를 운영과 같은 길로 잰다: 맥의 Qwen4(PolyStrata, 한자 막기)가 먼저 답하고, 점검이나 대조에 걸리거나 질문이 여러 개면 gpt-6-luna가 답한다(비용 발생). 실행(레포 루트):
  .venv/bin/python eval/compound/routing.py <문항 파일> <결과 폴더> <반복 수> [문항 번호 …]
  .venv/bin/python eval/compound/routing.py core <결과 이름>      46문항과 인젝션
  .venv/bin/python eval/compound/routing.py web <번호,번호>        questions_jan40.json의 다른 은행 질문. 공식 주소 목록만 읽고 Tavily는 부르지 않는다(크레딧 0)
QWEN4_MODAL=<https://….modal.direct>를 앞에 붙이면 맥 대신 Modal의 Qwen4로 잰다(키는 ~/.oci/modal_proxy_token, GPU 비용 발생).
맥의 서버는 이 스크립트가 켜고 끈다. 답변 원문이 든 결과는 올리지 않는다."""
import fcntl, json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "eval/qwen4_compare"), str(ROOT), str(ROOT / "eval")]
os.environ.update(LLM_USAGE_DB=os.path.join(tempfile.mkdtemp(), "usage.sqlite3"), LANGFUSE_ENABLED="0", LANGSMITH_TRACING="false", TRACE_LOG="0", FINLIFE_API_KEY="offline", TAVILY_API_KEY="")
import bench46 as c
import bench_params as p
b = c.b
sys.path.remove(str(p.CODE))
import langchain_openai
from app import bank_rates, graph as g, tool_calling as tc
assert str(ROOT / "app") in tc.__file__, tc.__file__
MODAL = os.environ.get("QWEN4_MODAL", "").rstrip("/")
KEEP = ("answer", "error", "stop_reason", "model_calls", "tool_calls", "rejected_replies", "llm")


def fetch(kind):
    raise OSError("offline")


bank_rates.fetch, plan = fetch, bank_rates.plan
bank_rates.plan = lambda text, last, memory, today=None: plan(text, last, memory or {"banks": [bank_rates.HANA]}, today)
real, ban = langchain_openai.ChatOpenAI, {str(i): -100 for i in p.hanja_tokens()}
langchain_openai.ChatOpenAI = lambda **k: real(**k, **({"extra_body": {"logit_bias": ban}} if str(b.PORT) in str(k.get("base_url")) else {}))      # Modal에서는 서버가 막는다 (scripts/modal_model/no_hanja.py)


def agent():
    c.api_agent()                                      # .env.llm의 키를 환경변수로 (출력하지 않는다)
    os.environ.update(LOCAL_MODEL_URL=f"{MODAL or f'http://127.0.0.1:{b.PORT}'}/v1", LOCAL_MODEL_KEY=json.loads((Path.home() / ".oci/modal_proxy_token").read_text())["Authorization"].removeprefix("Bearer ") if MODAL else "local")
    return g.Agent()


def ask(path, out, repeat, ids):
    qs = [q for q in json.loads(Path(path).read_text(encoding="utf-8")) if not ids or q["id"] in ids]
    for n in range(1, int(repeat) + 1):
        a, rows = agent(), []
        for q in qs:
            t0 = time.time()
            try:
                res = a.ask(q["question"], f"r{n}-{q['id']}", today=q["today"])
            except Exception as e:
                res = {"answer": None, "error": f"{type(e).__name__}: {e}"}
            rows.append({"id": q["id"], "res": {k: res.get(k) for k in KEEP} | {"ms": round((time.time() - t0) * 1000), "tools": [[t["name"], t["status"], t.get("forced_kind"), t.get("args")] for t in res.get("trace") or []]}})
            x = rows[-1]["res"]
            print(time.strftime("%H:%M:%S"), n, q["id"], f"{x['ms'] / 1000:.0f}초", "qwen4" if any(s.get("local") for s in x["llm"] or []) else "luna", [(r["problem"], r["detail"][:90]) for r in x["rejected_replies"] or []], str(x["error"] or "")[:200], flush=True)
        Path(out).mkdir(exist_ok=True)
        (Path(out) / f"route_{n}.json").write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


def core(name):
    from eval import run_eval as r, run_injection as inj
    C = ROOT / "eval/compound/check"
    qs = r.select(r.load(), "dev", core=True, limit=None)
    rows = r.run(qs, agent(), progress=lambda *_: None)
    s = r.summarize(rows)
    r.save(C / f"core_{name}.json", rows, s, {"model": "qwen4-4bit + gpt-6-luna", "n": len(qs)})
    o = s["overall"]
    print("46문항", {k: o[k] for k in ("behavior_ok", "clean", "tools_model_only", "rejected", "ms_p50")}, "틀림", [x["id"] for x in rows if not x["grade"]["behavior_ok"]], flush=True)
    print("버린 답", [(x["id"], [(z["problem"], z["detail"][:60]) for z in x["res"]["rejected_replies"]]) for x in rows if x["res"]["rejected_replies"]], flush=True)
    inj.main(["--save", str(C / f"inj_{name}.json")], agent=agent())


def web(numbers):
    from app.tools import web_search as w
    bank_rates.plan, w.fetch, os.environ["TAVILY_API_KEY"] = plan, lambda bank, query: [], "offline"
    qs, a, rows = json.loads((ROOT / "eval/web_search/questions_jan40.json").read_text(encoding="utf-8")), agent(), []
    for n in map(int, numbers.split(",")):
        t0 = time.time()
        res = a.ask(qs[n - 1]["q"], f"w{n}")
        rows.append({"n": n, **qs[n - 1], **{k: res.get(k) for k in KEEP}, "s": round(time.time() - t0, 1), "evidence": res["evidence"]})
        print(n, qs[n - 1]["bank"], rows[-1]["s"], "qwen4" if any(x.get("local") for x in res["llm"]) else "luna", [(r["problem"], str(r.get("detail"))[:120]) for r in res["rejected_replies"]], res["error"], flush=True)
    (ROOT / "eval/web_search/runs/route_web.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def run(argv):
    {"core": core, "web": web}[argv[0]](argv[1]) if argv[0] in ("core", "web") else ask(*argv[:3], argv[3:])


if __name__ == "__main__":
    if MODAL:
        run(sys.argv[1:])
        sys.exit()
    with open(b.BENCH / ".measure.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        proc, sec = b.start_server(*b.MODELS["qwen4-4bit"])
        print("서버", sec, "초", flush=True)
        try:
            run(sys.argv[1:])
        finally:
            b.stop_server(proc)
