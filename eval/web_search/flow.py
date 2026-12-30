"""웹 검색 답변의 시험용 흐름 (운영 챗봇에는 연결하지 않음). 실행(레포 루트):
  .venv/bin/python eval/web_search/flow.py "카카오뱅크 정기예금을 중도해지하면 이율이 어떻게 돼요?" …     화면에 보일 순서대로 출력. 답마다 luna가 대조하므로 비용이 든다
Qwen4가 검색 → 생각을 켜고 답함(쓰는 대로 보여 줌) → gpt-6-luna가 자료와 대조 → 걸리면 luna가 같은 자료로 다시 써서 바꾼다.
  .venv/bin/python eval/web_search/flow.py FILE=questions_new30.json     파일의 질문을 모두 물어 runs_new30/에 저장 (끝난 것은 건너뜀)
생각하는 양: 답할 때는 low(medium과 틀린 수가 같고 빠름), 2026-12-29 reading.py 비교.
대조를 luna가 하는 까닭: Qwen4가 통과시킨 틀린 답 4개 중 3개를 잡았다(맞은 답 13개 중 4개는 잘못 거름). 2026-12-29 check_luna.py."""
import fcntl
import json
import os
import sys
import time

import run as r
from reading import READ, VERIFY, material, parse
from run import ROOT, TODAY, cited, for_model, w
from app.answer_check import foreign_script


CHECK = VERIFY + "\n전화번호는 코드가 이미 확인했으므로 보지 않는다. 답변이 근거로 적지 않은 다른 자료를 언급한 것도 문제로 보지 않는다."


def stream(chat, messages, show=None):
    """답을 줄 단위로 show에 넘기고 전체를 돌려준다. 줄 단위인 것은 지어낸 전화번호를 보여 주기 전에 빼기 위해서다."""
    reply, sent = None, 0
    for part in chat.stream(messages):
        reply = part if reply is None else reply + part
        end = reply.content.rfind("\n") + 1
        if show and end > sent and reply.content[sent:end].strip():
            show(reply.content[sent:end])
            sent = end
    if show and reply.content[sent:].strip():
        show(reply.content[sent:])
    return reply


def problem(chat, question, said, sources):
    """답에 문제가 있으면 그 이유, 없으면 None. 판정을 읽지 못하면 문제로 본다."""
    from langchain_core.messages import HumanMessage, SystemMessage
    if not said.strip():
        return "빈 답"
    if foreign_script(said):
        return "다른 나라 글자"
    if not sources:
        return None                                    # 찾은 자료가 없으면 대조할 것도, luna에 줄 것도 없다
    shown = material(sources, set(cited(said, sources)[0]) or None)
    verdict = parse(chat.invoke([SystemMessage(CHECK), HumanMessage(f"질문: {question}\n\n{shown}\n\n답변:\n{said}")]).content)
    if not isinstance(verdict, dict):
        return "판정을 읽지 못함"
    failed = [k for k in ("product", "numbers", "grounded") if verdict.get(k) is not True]
    return f"{', '.join(failed)}: {verdict.get('why', '')}" if failed else None


def answer(question, quick, careful, checker, luna, on):
    """quick: 검색어를 정하는 Qwen4(생각 끔), careful: 답하는 Qwen4(생각 켬), checker: 대조하는 모델(luna), luna: 걸린 답을 다시 쓰는 모델.
    on(종류, 글)로 화면에 보일 것을 알린다: status · text · done · replace."""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from app.tool_calling import _plain_text
    t0, at = time.time(), {}

    def tell(kind, text):
        if kind == "text":
            if foreign_script(text):                   # 보여 주기 전에 멈추고 luna로 넘긴다
                raise ValueError("다른 나라 글자")
            at.setdefault("first", round(time.time() - t0, 1))
            text = w.drop_unknown_phones(text, sources)
            if not at.get("named"):                    # 어느 상품의 자료인지 코드가 맨 앞에 붙인다
                at["named"], text = True, w.products_line(sources) + text
        on(kind, text)
    messages, sources, searches, said, why = [SystemMessage(r.PROMPT), HumanMessage(question)], [], [], "", None
    try:
        tell("status", "웹에서 찾는 중입니다")
        while True:
            last = len(searches) >= r.MAX_SEARCHES
            if searches:
                reply = _plain_text(stream(careful, messages, lambda s: tell("text", s)) if not last else stream(careful.bind(tool_choice="none"), messages, lambda s: tell("text", s)))
            else:
                reply = _plain_text(quick.invoke(messages))
                if not reply.tool_calls:
                    tell("text", reply.content)
            messages.append(reply)
            if last or not reply.tool_calls:
                break
            for call in reply.tool_calls:
                if len(searches) >= r.MAX_SEARCHES:
                    result = {"status": "limit", "message": "더 찾을 수 없다. 지금까지 찾은 자료로 답한다."}
                else:
                    found = w.web_search(call["args"].get("bank"), call["args"].get("query"), TODAY)
                    searches.append(call["args"])
                    result = for_model(found, sources)
                messages.append(ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=call["id"], name=call["name"]))
            tell("status", "자료를 꼼꼼히 확인하는 중입니다")
        said = w.drop_unknown_phones(reply.content, sources)
        at["answered"] = round(time.time() - t0, 1)
        if reply.response_metadata.get("finish_reason") == "length":
            why = "답이 중간에 끊김"
        else:
            tell("status", "자료와 대조하는 중입니다")
            why = problem(checker, question, said, sources)
    except Exception as e:                             # 끊김 · 컨텍스트 초과: 사용자는 답을 받아야 한다
        why = f"{type(e).__name__}: {e}"[:200]
    first_said, by = said, "qwen4"
    if why:
        by = "luna"
        tell("status", "답을 다시 확인하고 있습니다")
        try:
            said = luna.invoke([SystemMessage(READ), HumanMessage(f"{material(sources) or '찾은 자료가 없다.'}\n\n질문: {question}")]).content
        except Exception as e:                         # luna가 꺼지면 대조도 못 한다: 확인하지 못한 답을 남기지 않는다
            said, by, why = "지금은 답을 확인하지 못했어요. 잠시 후 다시 물어봐 주세요.", "none", f"{why} / {type(e).__name__}"
        said = w.drop_unknown_phones(said, sources)
    head, bank = w.products_line(sources), next((s.get("bank") for s in reversed(searches) if s.get("bank")), None)
    tail = w.where_to_look(said, bank, question)       # 답을 찾지 못했으면 직접 확인할 공식 주소를 붙인다
    at.pop("named", None)
    if why:
        on("replace", head + said + tail)
    else:
        if tail:
            on("text", tail)
        on("done", "자료와 대조했습니다")
    said = head + said + tail
    return {"said": said, "by": by, "why": why, "qwen_said": first_said, "sources": sources, "searches": searches, **at, "sec": round(time.time() - t0, 1)}


def models(b):
    from langchain_openai import ChatOpenAI

    def qwen(effort, max_tokens):
        return ChatOpenAI(base_url=f"http://127.0.0.1:{b.PORT}/v1", api_key="local", model="qwen4-35b-a3b", temperature=0, max_tokens=max_tokens, timeout=300, max_retries=0, reasoning_effort=effort)
    def api(max_tokens):
        return ChatOpenAI(model="gpt-6-luna", api_key=r.secret("OPENAI_API_KEY"), max_tokens=max_tokens, timeout=60, max_retries=1)
    return qwen("none", 300).bind_tools([w.SPEC]), qwen("low", 3000).bind_tools([w.SPEC]), api(3000), api(1200)


def main(questions):
    import bench10 as b
    os.environ["TAVILY_API_KEY"] = r.secret("TAVILY_API_KEY")
    w.fetch = r.cached
    lock = open(ROOT.parent / "qwen4-bench/.measure.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    proc, _ = b.start_server(*b.MODELS["qwen4-4bit"])
    file = next((a[5:] for a in questions if a.startswith("FILE=")), None)
    try:
        if file:
            path = r.HERE / "runs_new30" / file
            path.parent.mkdir(exist_ok=True)
            rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            chats = models(b)
            for x in json.loads((r.HERE / file).read_text(encoding="utf-8")):
                if any(x["q"] == y["q"] for y in rows):
                    continue
                shown = []
                try:
                    got = answer(x["q"], *chats, lambda kind, text: shown.append([kind, text]))
                except Exception as e:
                    got = {"said": "", "by": "error", "why": f"{type(e).__name__}: {e}"[:300]}
                rows.append({**x, **got, "shown": shown})
                path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                print(time.strftime("%H:%M:%S"), x["bank"], x["topic"], {k: got.get(k) for k in ("by", "first", "answered", "sec", "why")}, flush=True)
            return
        for question in questions:
            print(f"\n### {question}", flush=True)
            got = answer(question, *models(b), lambda kind, text: print(f"[{kind}] {text}", flush=True))
            print({k: got.get(k) for k in ("by", "why", "searches", "first", "answered", "sec")}, flush=True)
    finally:
        b.stop_server(proc)


if __name__ == "__main__":
    main(sys.argv[1:])
