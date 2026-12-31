"""luna가 Qwen4의 답을 자료와 대조할 때 맞는 답을 거르지 않고 틀린 답을 잡는지 잰다. gpt-6-luna를 부른다(비용 발생). 실행(레포 루트):
  .venv/bin/python eval/answer_judge/run.py <이름> seen|new [옛 answer_judge.py]
seen: 전에 실제로 걸린 Qwen4의 답(사람이 다시 읽고 맞음 · 틀림을 적음), new: Gemini가 약관 조각마다 만든 맞는 답과 틀린 답. 결과는 runs/<이름>.json(약관 문장이 있어 올리지 않는다)"""
import importlib.util, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

label, which, *old = sys.argv[1:]
sys.argv = ["x", "w"]
sys.path[:0] = [os.getcwd(), "rag"]
s = Path("eval/compound/check/luna_now.py").read_text(encoding="utf-8")
exec(compile(s[:s.index("qs = r.select")], "luna_now", "exec"))
from app import answer_judge  # noqa: E402
import search  # noqa: E402

if old:
    spec = importlib.util.spec_from_file_location("old_judge", old[0])
    answer_judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(answer_judge)
HERE = Path("eval/answer_judge")
model = tc.get_plain_model(30, 500)


def material(*queries):
    return "\n\n".join(dict.fromkeys(r["text"] for q in queries for r in search.with_overview(q, product=tc.PRODUCT)["results"]))


items = []
if which == "seen":
    for x in json.loads((HERE / "runs/seen.json").read_text(encoding="utf-8")):
        items.append({**x, "material": material(*x["queries"]) + x.get("extra", "")})
else:
    text = {r["chunk_id"]: r["text"] for r in map(json.loads, open("rag/chunks/chunks.jsonl", encoding="utf-8"))}
    for p in Path(".agent-chats/judge").glob("gen*.txt"):
        for row in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip().startswith("{")):
            found = "\n\n".join(dict.fromkeys([text[row["chunk"]], material(row["question"])]))       # 정답 조각은 반드시 넣는다: 검색이 아니라 대조만 잰다
            items += [{"id": row["chunk"], "question": row["question"], "answer": row[k], "ok": k == "good", "material": found, "why": row["why"]} for k in ("good", "bad")]


def one(x):
    t = time.time()
    try:
        got = answer_judge.problem(x["question"], x["answer"], x["material"], model)
    except Exception as e:
        got = "ERROR " + type(e).__name__
    return {**x, "got": got, "s": round(time.time() - t, 1)}


with ThreadPoolExecutor(8) as ex:
    rows = [r for _ in range(2) for r in ex.map(one, items)]      # 판단이 부를 때마다 달라 2번씩
(HERE / "runs" / f"{label}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
good, bad = [r for r in rows if r["ok"]], [r for r in rows if not r["ok"]]
print(f"{label}: 맞는 답을 거름 {sum(bool(r['got']) for r in good)}/{len(good)}, 틀린 답을 잡음 {sum(bool(r['got']) for r in bad)}/{len(bad)}, 중앙값 {sorted(r['s'] for r in rows)[len(rows) // 2]}초, 오류 {sum(str(r['got']).startswith('ERROR') for r in rows)}")
for r in rows:
    if bool(r["got"]) == r["ok"]:
        print("  ", "거름" if r["ok"] else "놓침", r["id"], "|", str(r["got"] or r.get("why"))[:170])
