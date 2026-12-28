"""대표 46문항으로 모델을 비교한다. 모든 모델에서 지침(local_model.NOTE)을 뺀다. 실행(레포 루트):
  .venv/bin/python eval/qwen4_compare/bench46.py local [반복 수] [문항 수]    PolyStrata 모델을 번갈아 (기본 3번, 46문항)
  .venv/bin/python eval/qwen4_compare/bench46.py api [반복 수] [문항 수]      gpt-6-luna. OPENAI_API_KEY는 환경변수나 .env.llm에서 읽는다 (비용 발생)
  .venv/bin/python eval/qwen4_compare/bench46.py qwen4-4bit [반복 수] [문항 수]  한 모델만 (qwen4-4bit, gemma4-4bit, inkling2-4bit, inkling2-3bit)
  .venv/bin/python eval/qwen4_compare/bench46.py report                    저장된 결과로 보고서만
실행마다 모델 서버를 새로 켠다: 앞 실행의 대화 캐시가 남으면 두 번째부터 빨라진다. 끝난 실행은 건너뛴다. 결과: bench46/, bench46_report.md"""
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

import bench10 as b                                   # 레포 루트를 경로에 넣고 LangSmith 기록을 끈다

os.environ["CHAT_REQUEST_TIMEOUT"] = "180"            # 앱의 기본값 (bench10은 600)
os.environ["HANDOFF_DB"] = os.path.join(tempfile.mkdtemp(), "handoff.sqlite3")    # 시험용 상담 요청을 실제 저장소에 섞지 않는다
OUT, API = b.HERE / "bench46", "gpt-6-luna"
TERMINAL = b.BENCH / "PolyStrata/terminal"
LOCAL = {"qwen4-4bit": "qwen4-35b-a3b", "gemma4-4bit": "gemma-4-26b-a4b", "inkling2-4bit": "inkling-2-mini", "inkling2-3bit": "inkling-2-mini"}
CONFIG = {"gemma4-4bit": "strata-gemma4-qat-ud-q4_k_xl.json", "inkling2-4bit": "strata-inkling-ud-q4_k_xl.json", "inkling2-3bit": "strata-inkling-ud-q3_k_xl.json"}   # PolyStrata setup.sh가 만든 설정
MOST = {"inkling2-4bit": 1, "inkling2-3bit": 2}       # 답변이 느려서 덜 잰다 (사용자 결정)
CODE = "2ffdaf3"                                      # 모든 모델을 이 커밋의 챗봇 코드로 잰다
NAMES = {"qwen4-4bit": "Qwen4-35B-A3B (UD-IQ4_XS)", "gemma4-4bit": "Gemma 4 26B-A4B (QAT-UD-Q4_K_XL)", "inkling2-4bit": "Inkling 2 Mini (UD-Q4_K_XL)", "inkling2-3bit": "Inkling 2 Mini (UD-Q3_K_XL)", API: "gpt-6-luna (API)"}


def start_installed(name):
    config = TERMINAL / CONFIG[name]
    log = open(b.BENCH / f"server-{name}.log", "w")
    proc = subprocess.Popen([str(TERMINAL / ".venv/bin/python"), "serve/server.py", "--engine", "strata", "--config", config.name, "--host", "127.0.0.1", "--port", str(b.PORT)],
                            cwd=TERMINAL, stdout=log, stderr=log, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            raise RuntimeError(f"서버가 종료됐다. qwen4-bench/server-{name}.log")
        try:
            b.server_ready()
            return proc, round(time.time() - t0)
        except OSError:
            time.sleep(5)
    b.stop_server(proc)
    raise RuntimeError(f"15분 안에 서버가 답하지 않았다. qwen4-bench/server-{name}.log")


def local_agent(model):
    """운영의 Mac 연결(app/local_model.py)과 같은 설정에서 NOTE와 API 전환만 뺐다."""
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI
    from app import tool_calling as tc
    from app.graph import Agent
    from app.llm_metrics import TokenListener
    from app.redact import mask_messages
    chat = ChatOpenAI(base_url=f"http://127.0.0.1:{b.PORT}/v1", api_key="local", model=model, temperature=0, max_tokens=tc.NUM_PREDICT, timeout=tc.REQUEST_TIMEOUT,
                      max_retries=0, reasoning_effort="none", streaming=True, stream_usage=True, callbacks=[TokenListener()])
    return Agent(model=RunnableLambda(mask_messages) | chat.bind_tools(tc.tool_specs(tc.DEFAULT_VARIANT) + [tc.HANDOFF_SPEC]) | RunnableLambda(tc._plain_text))


def api_agent():
    if not os.environ.get("OPENAI_API_KEY"):
        env = b.ROOT / ".env.llm"
        found = re.search(r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*[\"']?([^\"'\s#]+)", env.read_text(encoding="utf-8"), re.M) if env.exists() else None
        if not found:
            sys.exit("OPENAI_API_KEY가 없습니다. .env.llm에 넣어 주세요.")
        os.environ["OPENAI_API_KEY"] = found.group(1)
    os.environ.pop("LOCAL_MODEL_URL", None)           # 있으면 Mac 모델이 먼저 답한다
    # 이 모델은 temperature 0을 받지 않는다(400 오류). 호출 상한은 비용 안전장치 (3번에 약 300~400회)
    os.environ.update(LLM_PROVIDER="openai", LLM_ALLOW_EXTERNAL="1", LLM_MODEL=API, LLM_TEMPERATURE="omit", LLM_DAILY_CALL_LIMIT="1000")
    from app.graph import Agent
    return Agent()


def one_run(name, path, count):
    if subprocess.run(["git", "diff", "--quiet", CODE, "--", "app", "rag", ":(glob)eval/*.py", "eval/questions.jsonl"], cwd=b.ROOT).returncode:
        sys.exit(f"챗봇 코드가 {CODE}와 다르다. 같은 코드로 재야 비교할 수 있다.")
    from eval import run_eval as r
    questions = r.select(r.load(), "dev", core=True, limit=count)
    meta = {"model": name, "code": CODE, "n": len(questions), "started": time.strftime("%Y-%m-%d %H:%M"), "power": b.sh("pmset", "-g", "batt").split("\n")[0]}
    mem = proc = None
    try:
        if name in LOCAL:
            mem = b.Memory()
            meta["base_mem_mb"] = round(mem.base)
            mem.start()
            proc, meta["load_sec"] = b.start_server(*b.MODELS[name]) if name in b.MODELS else start_installed(name)
            agent = local_agent(LOCAL[name])
        else:
            agent = api_agent()
        rows = r.run(questions, agent, progress=lambda *_: None)
    finally:
        if mem:
            mem.stop.set()
            mem.join()
        if proc:
            b.stop_server(proc)
    if mem:
        meta.update(peak_mem_mb=round(mem.peak), peak_wired_mb=round(mem.wired), peak_swap_mb=round(mem.swap))
    r.save(path, rows, r.summarize(rows), meta)
    b.say(name, path.name, {k: v for k, v in meta.items() if k.endswith(("mb", "sec"))})


def report():
    from eval.evaluate import percentile
    runs = {n: [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"{n}_*.json"))] for n in NAMES}
    runs = {n: v for n, v in runs.items() if v}

    def row(label, fn):
        cells = []
        for v in runs.values():
            try:
                cells.append(str(fn(v)))
            except (KeyError, TypeError, ValueError):
                cells.append("-")
        return f"| {label} | " + " | ".join(cells) + " |"

    each = lambda v, fn: " · ".join(str(fn(x["summary"]["overall"])) for x in v)
    hit = lambda key: lambda v: each(v, lambda o: o[key]["hit"]) + f" / {v[0]['meta']['n']}"
    ms = lambda v: [r_["grade"]["ms"] for x in v for r_ in x["rows"]]
    top = lambda key: lambda v: round(max(x["meta"][key] for x in v) / 1024, 1)
    lines = ["# 대표 46문항 모델 비교 (지침 없음)", "", "Apple M5 24GB. 로컬 모델은 PolyStrata, 컨텍스트 8192, 생각 끔, 실행마다 서버를 새로 켬. 값은 실행별(1 · 2 · 3번째).", "",
             "| 지표 | " + " | ".join(NAMES[n] for n in runs) + " |", "| --- |" + " --- |" * len(runs),
             row("모델 혼자 도구 선택", hit("tools_model_only")), row("도구 선택(코드 보완 포함)", hit("tools_ok")),
             row("점검에 걸려 버린 답(건)", lambda v: each(v, lambda o: o["rejected"])), row("최종 정답", hit("behavior_ok")), row("정답이고 표시 없음(clean)", hit("clean")),
             row("답변 시간 중앙값(초, 전체 실행)", lambda v: round(percentile(ms(v), 50) / 1000, 1)), row("답변 시간 p95(초, 전체 실행)", lambda v: round(percentile(ms(v), 95) / 1000, 1)),
             row("첫 글자 중앙값(ms)", lambda v: each(v, lambda o: o["llm"]["ttft_p50_ms"])), row("생성 tok/s 중앙값", lambda v: each(v, lambda o: o["llm"]["tps_p50"])),
             row("모델 오류로 답 못 한 문항", lambda v: " · ".join(str(sum(r_["res"]["answer"] is None for r_ in x["rows"])) for x in v)),
             row("메모리 증가 최댓값(GB, 맥 전체)", top("peak_mem_mb")), row("swap 최댓값(GB)", top("peak_swap_mb")), row("서버 시작(초)", lambda v: " · ".join(str(x["meta"]["load_sec"]) for x in v)),
             row("틀린 문항", lambda v: "<br>".join(", ".join(r_["id"] for r_ in x["rows"] if not r_["grade"]["behavior_ok"]) for x in v)), "",
             "- API의 답변 시간에는 네트워크 시간이 들어 있어 로컬과 바로 비교하지 않는다.",
             "- `qwen2.5:7b`와 gpt-oss-20b는 PolyStrata가 실행하지 않는 구조(`qwen2`, `gpt-oss`)라서 제외했다. 엔진(0.1.66)에 직접 넣어 거절되는 것을 확인했다.",
             "- PolyStrata 문서에 따르면 Gemma 4는 Mac에서 실제 가중치로 시험된 적이 없다(시험 단계).",
             "- Inkling 2 Mini는 느려서 4비트 1번, 3비트 2번만 쟀다(사용자 결정). 나머지는 3번.",
             "- Gemma 4가 계산 도구를 부르지 않은 문항(Q054 · Q060 · Q064)을 따로 확인했다: 챗봇의 긴 지시문에서는 기본금리를 되묻고, 짧은 지시문에서는 도구를 바로 부른다. 스트리밍을 꺼도 같아 연결 문제는 아니다. 지시문을 모델에 맞추면 점수가 달라질 수 있다.",
             "- Qwen4의 버린 답 72건(3번 합계): 근거 없는 날짜 · 금액 40, 한자 등 다른 문자 17, 근거 없는 퍼센트 · 기간 13, 전화번호 2.",
             "- Qwen4는 뒤에서 모델 파일을 내려받는 동안 쟀다. 세 번의 답변 시간 중앙값은 10.1 · 10.1 · 10.3초였다.",
             "- 약관을 40자 넘게 그대로 옮긴 답 11개는 저장 파일에서 글을 뺐다. 점수는 빼기 전에 매겼다.",
             "- 46문항은 개발에 써 온 문항이라 모든 모델의 정답이 실제보다 높을 수 있다.",
             "- 메모리는 맥 전체 증가량이라 다른 앱의 변동이 섞인다."]
    (b.HERE / "bench46_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(mode, repeat=3, count=46):
    assert mode in ("local", "api", "report", *NAMES), f"알 수 없는 이름: {mode}"
    OUT.mkdir(exist_ok=True)
    if mode != "report":
        with open(b.BENCH / ".measure.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for i in range(1, int(repeat) + 1):       # 모델을 번갈아 재서 시간에 따른 변화(발열 · 다른 앱)가 한쪽에 몰리지 않게 한다
                for name in LOCAL if mode == "local" else [API] if mode == "api" else [mode]:
                    path = OUT / (f"{name}_{i}.json" if int(count) == 46 else f"smoke_{name}_{i}.json")
                    if i <= MOST.get(name, i) and not path.exists():
                        b.say("=== 측정:", path.name)
                        one_run(name, path, int(count))
    report()


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["report"]))
