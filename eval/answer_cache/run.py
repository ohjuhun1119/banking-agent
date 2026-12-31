"""답 캐시가 '뜻이 같은 질문'만 고르는지 잰다. Gemini가 만든 질문 쌍(A의 답을 B에 그대로 줘도 되면 same, 아니면 diff)을 쓴다. gpt-6-luna를 부른다(비용 발생). 실행(레포 루트):
  .venv/bin/python eval/answer_cache/run.py old|new       # old: 규칙을 고치며 본 260쌍, new: 처음 보는 쌍. 결과는 runs/<이름>.json(약관 문장이 있어 올리지 않는다)
A의 답은 지금 챗봇이 쓴 답이다. 다른 은행 질문은 검색 크레딧을 쓰지 않으려고 모델이 자료 없이 쓴 글을 답 자리에 넣는다(고르는 능력만 본다)."""
import json, os, re, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

which = sys.argv[1]
sys.argv = ["x", "w"]
sys.path.insert(0, os.getcwd())
os.environ["LLM_USAGE_DB"] = tempfile.mkdtemp() + "/u.sqlite3"
s = Path("eval/compound/check/luna_now.py").read_text(encoding="utf-8")
exec(compile(s[:s.index("qs = r.select")], "luna_now", "exec"))
from app import answer_cache as ac, usage  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

HERE, DAY = Path("eval/answer_cache"), "2026-12-31"
usage.DEFAULT_CACHE_LIMIT = 10**6
lines = Path(".agent-chats/cache_pairs", {"old": "out.txt", "new": "out2.txt"}[which]).read_text(encoding="utf-8").splitlines()
picked = [json.loads(x) for x in lines if x.strip().startswith("{")]
a, plain = agent(), tc.get_plain_model(20, 400)
store = HERE / "runs/answers.json"
answers = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}


def answer_of(q):
    if q not in answers:
        if (set(bank_rates.find_banks(q)) - {bank_rates.HANA}) or "적금" in q or re.search(r"대출", q) and "담보" not in q:
            answers[q] = "(모델이 쓴 글) " + plain.invoke([SystemMessage("은행 상담원처럼 두세 문장으로 답한다. 시험용이라 내용은 그럴듯하면 된다."), HumanMessage(q)]).content
        else:
            answers[q] = a.ask(q, "a" + str(abs(hash(q))), DAY)["answer"] or ""
    return answers[q]


def one(p):
    A, B = p["a"], p["b"]
    banks = [tuple(b for b in bank_rates.find_banks(x) if b != "하나은행") for x in (A, B)]      # 은행을 말하지 않으면 하나은행으로 본다(운영과 같다)
    out = {**p, "stage": None, "hit": False}
    if banks[0] != banks[1]:
        return {**out, "stage": "은행"}
    if not ac.usable(A, []) or not ac.usable(B, []):
        return {**out, "stage": "쓸 수 없는 질문"}
    if ac._key(A) == ac._key(B):
        return {**out, "stage": "글이 같음", "hit": True}
    ta, tb = ac.topics(A), ac.topics(B)
    if ta != tb:
        return {**out, "stage": "주제", "topics": [sorted(ta), sorted(tb)]}
    near = sum(x * y for x, y in zip(ac._vector(A), ac._vector(B)))
    out["near"] = round(near, 3)
    if near < ac.NEAR:
        return {**out, "stage": "거리"}
    out["answer"] = answer_of(A)
    t0 = time.perf_counter()
    try:
        ok = ac._agrees({"question": A, "answer": out["answer"]}, B, [], None)
    except Exception as e:                                   # 운영에서도 응답이 늦으면 저장된 답을 쓰지 않는다
        return {**out, "stage": "응답 없음", "error": type(e).__name__}
    return {**out, "stage": "모델", "hit": ok, "ms": round((time.perf_counter() - t0) * 1000)}


with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(one, picked))
(HERE / "runs").mkdir(exist_ok=True)
store.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
(HERE / f"runs/{which}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
for label in ("same", "diff"):
    R = [r for r in rows if r["label"] == label]
    print(label, len(R), "저장된 답을 씀", sum(r["hit"] for r in R), "| 멈춘 곳", {k: sum(r["stage"] == k and not r["hit"] for r in R) for k in ("은행", "쓸 수 없는 질문", "주제", "거리", "모델", "응답 없음")})
for r in rows:
    if r["hit"] and r["label"] == "diff":                    # 저장된 답이 정말 틀린지는 읽고 판정한다
        print(r["id"], r["label"], r["stage"], r.get("near", ""), r.get("topics", ""), "|", r["a"], "|", r["b"])
