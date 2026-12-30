"""답을 만들 때 쓰는 설정(하이퍼파라미터)을 바꿔 대표 46문항으로 비교한다. 생각 기능은 모두 끈다. 실행(레포 루트):
  .venv/bin/python eval/qwen4_compare/bench_params.py all            정해 둔 순서로 모두 (끝난 실행은 건너뜀)
  .venv/bin/python eval/qwen4_compare/bench_params.py one <설정> <번호> [문항 수]
  .venv/bin/python eval/qwen4_compare/bench_params.py report         저장된 결과로 보고서만
기준값(temperature 0)은 bench46/의 결과를 그대로 쓴다. 그래서 챗봇 코드도 그때(2ffdaf3)의 것을 qwen4-bench/code-2ffdaf3에 꺼내 쓴다:
  git archive 2ffdaf3 | tar -x -C <폴더>, rag/chroma_db와 rag/chunks는 레포의 것을 링크
결과: bench_params/, bench_params_report.md"""
import fcntl
import json
import re
import statistics as st
import subprocess
import sys
import time

import bench46 as c                                    # 환경변수(대기 시간 · 시험용 상담 저장소)도 여기서 정해진다

b = c.b
CODE = b.BENCH / f"code-{c.CODE}"
sys.path[:0] = [str(CODE)]
OUT = b.HERE / "bench_params"
QWEN, GEMMA, INKLING = "qwen4-4bit", "gemma4-4bit", "inkling2-4bit"
CARD_QWEN = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
# 이름: (모델, 표에 적을 말, 보내는 값, 한자 막기, 검색 결과 수)
SETTINGS = {
    "qwen-t07-p0": (QWEN, "0.7 / 0.80 / 20, presence 0", {**CARD_QWEN, "presence_penalty": 0.0}, False, 5),
    "qwen-t07-p15": (QWEN, "0.7 / 0.80 / 20, presence 1.5 (권장)", {**CARD_QWEN, "presence_penalty": 1.5}, False, 5),
    "gemma-t05": (GEMMA, "0.5 / 0.95 / 64", {"temperature": 0.5, "top_p": 0.95, "top_k": 64}, False, 5),
    "gemma-t10": (GEMMA, "1.0 / 0.95 / 64 (권장)", {"temperature": 1.0, "top_p": 0.95, "top_k": 64}, False, 5),
    "inkling-t05": (INKLING, "0.5", {"temperature": 0.5}, False, 5),
    "inkling-t10": (INKLING, "1.0 (권장)", {"temperature": 1.0}, False, 5),
}
for base, label, values in (("qwen-t0", "0", {"temperature": 0}), ("qwen-t07-p0", SETTINGS["qwen-t07-p0"][1], SETTINGS["qwen-t07-p0"][2]),
                            ("qwen-t07-p15", SETTINGS["qwen-t07-p15"][1], SETTINGS["qwen-t07-p15"][2])):
    SETTINGS[f"{base}-nohanja"] = (QWEN, f"{label} + 한자 막기", values, True, 5)
    SETTINGS[f"{base}-k3"] = (QWEN, f"{label} + 검색 3개", values, False, 3)
    SETTINGS[f"{base}-nohanja-k3"] = (QWEN, f"{label} + 한자 막기 + 검색 3개", values, True, 3)
FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")      # app/answer_check.py와 같은 범위 (한자 · 가나)


def hanja_tokens() -> list[int]:
    """한자 · 가나가 든 토큰 번호. 여러 토큰으로 쪼개 쓰는 드문 한자는 막지 못한다."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]     # GPT-2 방식 어휘집: 바이트를 글자로 바꿔 적어 두었다
    byte = {chr(n): n for n in printable} | {chr(256 + i): n for i, n in enumerate(n for n in range(256) if n not in printable)}
    vocab = json.loads((b.BENCH / "pkg/tokenizer/vocab.json").read_text(encoding="utf-8"))
    return sorted(i for word, i in vocab.items() if all(ch in byte for ch in word) and FOREIGN.search(bytes(byte[ch] for ch in word).decode("utf-8", "ignore")))


def agent_for(name):
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI
    from app import tool_calling as tc
    from app.graph import Agent
    from app.llm_metrics import TokenListener
    from app.redact import mask_messages
    assert str(CODE) in tc.__file__, tc.__file__
    model, _, values, nohanja, k = SETTINGS[name]
    values = dict(values)
    extra = {"top_k": values.pop("top_k")} if "top_k" in values else {}
    if nohanja:
        ids = hanja_tokens()
        b.say("막은 토큰", len(ids))
        extra["logit_bias"] = {str(i): -100 for i in ids}
    chat = ChatOpenAI(base_url=f"http://127.0.0.1:{b.PORT}/v1", api_key="local", model=c.LOCAL[model], max_tokens=tc.NUM_PREDICT, timeout=tc.REQUEST_TIMEOUT, max_retries=0,
                      reasoning_effort="none", streaming=True, stream_usage=True, callbacks=[TokenListener()], extra_body=extra or None, **values)
    kw = {}
    if k != 5:
        from rag.search import search_terms
        kw["search_fn"] = lambda q, **more: search_terms(q, **{**more, "k": k})
    return Agent(model=RunnableLambda(mask_messages) | chat.bind_tools(tc.tool_specs(tc.DEFAULT_VARIANT) + [tc.HANDOFF_SPEC]) | RunnableLambda(tc._plain_text), **kw)


def one(name, n, count=None):
    from eval import run_eval as r
    assert str(CODE) in r.__file__, r.__file__
    model = SETTINGS[name][0]
    questions = r.select(r.load(), "dev", core=True, limit=count)
    meta = {"setting": name, "model": model, "code": c.CODE, "n": len(questions), "started": time.strftime("%Y-%m-%d %H:%M"), "power": b.sh("pmset", "-g", "batt").split("\n")[0]}
    mem, proc = b.Memory(), None
    mem.start()
    try:
        proc, meta["load_sec"] = b.start_server(*b.MODELS[model]) if model in b.MODELS else c.start_installed(model)
        rows = r.run(questions, agent_for(name), progress=lambda *_: None)
    finally:
        mem.stop.set()
        mem.join()
        if proc:
            b.stop_server(proc)
    meta.update(peak_swap_mb=round(mem.swap))
    OUT.mkdir(exist_ok=True)
    r.save(OUT / f"{'smoke_' if count else ''}{name}_{n}.json", rows, r.summarize(rows), meta)
    o = r.summarize(rows)["overall"]
    b.say(name, n, o["behavior_ok"], "도구", o["tools_model_only"], "버린 답", o["rejected"], "중앙값", o["ms_p50"])


BASE = {QWEN: "qwen-t0", GEMMA: "gemma-t0", INKLING: "inkling-t0"}


def saved(name):
    folder, stem = (c.OUT, next(m for m, v in BASE.items() if v == name)) if name in BASE.values() else (OUT, name)
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{stem}_[0-9].json"))]


def score(name):
    """견주는 값: 정답 평균, 같으면 버린 답이 적은 것."""
    v = [x["summary"]["overall"] for x in saved(name)]
    return st.mean(o["behavior_ok"]["hit"] for o in v), -st.mean(o["rejected"] for o in v)


def everything():
    def need(name, times):
        for n in range(1, times + 1):
            if (OUT / f"{name}_{n}.json").exists():
                continue
            for attempt in (1, 2):                     # 서버가 한 번 죽어도 밤새 멈춰 있지 않게
                if subprocess.run([sys.executable, __file__, "one", name, str(n)]).returncode == 0:
                    break
                b.say("실패", name, n, attempt)
                time.sleep(60)
        report()
    first = {QWEN: ["qwen-t07-p0", "qwen-t07-p15"], GEMMA: ["gemma-t05", "gemma-t10"], INKLING: ["inkling-t05", "inkling-t10"]}
    for name in (x for names in first.values() for x in names):
        need(name, 1)
    done = lambda names: [x for x in names if saved(x)]
    for model in (QWEN, GEMMA):
        need(max(done(first[model]), key=score), 3)    # 새 설정 중 나은 것을 3번까지
    best = max(["qwen-t0", *[x for x in done(first[QWEN]) if len(saved(x)) == 3]], key=score)
    b.say("Qwen4에서 고른 설정", best)
    need(f"{best}-nohanja", 3)
    base = max(done([best, f"{best}-nohanja"]), key=score)
    b.say("검색 3개를 붙일 설정", base)
    need(f"{base}-k3", 3)
    good = max(done(first[INKLING]), key=score)
    if score(good)[0] > st.median(x["summary"]["overall"]["behavior_ok"]["hit"] for x in saved("qwen-t0")):
        need(good, 3)
    b.say("모두 끝")


def report():
    from eval.evaluate import percentile
    names = [x for m, first in BASE.items() for x in [first, *[k for k, v in SETTINGS.items() if v[0] == m]] if saved(x)]
    lines = ["# 답을 만드는 설정 비교 (대표 46문항, 생각 끔)", "", f"Apple M5 24GB, PolyStrata, 챗봇 코드 `{c.CODE}`. 값은 실행별. 설정은 temperature / top_p / top_k 순서. temperature 0은 2026-12-28에 잰 기준값이다.", "",
             "| 모델 | 설정 | 최종 정답 (/46) | 합계 | 모델 혼자 도구 선택 (/46) | 버린 답(건) | 그중 한자 · 가나(건) | 답변 중앙값(초) | p95(초) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in names:
        runs = saved(name)
        each = lambda fn: " · ".join(str(fn(x)) for x in runs)
        hit = lambda key: each(lambda x: x["summary"]["overall"][key]["hit"])
        ms = [q["grade"]["ms"] for x in runs for q in x["rows"]]
        model = next((m for m, v in BASE.items() if v == name), None) or SETTINGS[name][0]
        label = "0 (기준)" if name in BASE.values() else SETTINGS[name][1]
        right, asked = sum(x["summary"]["overall"]["behavior_ok"]["hit"] for x in runs), sum(x["meta"]["n"] for x in runs)
        lines.append(f"| {c.NAMES[model]} | {label} | {hit('behavior_ok')} | {right}/{asked} ({right / asked:.0%}) | {hit('tools_model_only')} | {each(lambda x: x['summary']['overall']['rejected'])} | "
                     f"{each(lambda x: sum(r['problem'] == 'language' for q in x['rows'] for r in q['res'].get('rejected_replies') or []))} | {percentile(ms, 50) / 1000:.1f} | {percentile(ms, 95) / 1000:.1f} |")
    lines += ["",
              "- **temperature는 0을 유지한다.** 올린 여섯 설정 가운데 기준보다 정답률이 높은 것은 없다. 차이가 실행마다 생기는 흔들림(Qwen4 기준 39~43개)과 비슷해서 0이 확실히 낫다고도 말할 수 없다.",
              "- **Qwen4 제작사 권장값(presence 1.5)은 한자 섞임이 늘었다**(실행당 4~8건 → 19건, 1번만 잼). 모델 카드에도 값을 높이면 다른 언어가 섞일 수 있다고 적혀 있다.",
              "- **한자 막기는 한자로 버린 답을 없앴다**(3번 합 17 → 0건). 버린 답 전체도 72 → 57건이다. 정답 수의 차이는 흔들림 안이다. 한자 · 가나가 든 토큰 58,888개를 `logit_bias` -100으로 막았다.",
              "- **검색 결과 3개는 효과를 말할 수 없다**(버린 답 57 → 57건). 개발용 36문항에서 정답 조항이 든 비율은 36/36에서 34/36으로 준다.",
              "- Gemma 4가 계산 도구를 부르지 않는 문제는 temperature를 바꿔도 그대로다(모델 혼자 도구 선택 22~23).",
              "", "한계:",
              "- 설정을 고른 문항과 점수를 낸 문항이 같다. 처음 보는 문항으로는 확인하지 않았다.",
              "- 새 설정 중 1번만 잰 것(Qwen4 권장값, Gemma 4 0.5, Inkling 두 설정)은 우연일 수 있다.",
              "- 기준은 하루 전에 쟀고 이번에는 swap을 더 썼다(최대 9.2GB, 기준은 8.0GB). 시간 차이는 설정 때문이라고 말할 수 없다.",
              "- 챗봇 코드가 답변의 1/2을 1월 2일로 읽어 맞는 답을 버리던 때의 것이다. 모든 설정에 똑같이 걸린다.",
              "- `qwen-t07-p0` 3번째의 Q005는 입력이 글자 수 한도(8,192토큰)를 넘어 답하지 못했다.",
              "", "틀린 문항:", *[f"- `{name}`: " + " / ".join(", ".join(q["id"] for q in x["rows"] if not q["grade"]["behavior_ok"]) for x in saved(name)) for name in names]]
    (b.HERE / "bench_params_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "report":
        report()
    elif what == "one":
        lock = open(b.BENCH / ".measure.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        everything()
