"""진행 상태 알림(/chat/stream)과 모델 성능 지표 시험. 모델은 가짜로 바꿔 끼운다."""
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402
from langchain_core.outputs import ChatGenerationChunk  # noqa: E402

from app import api, llm_metrics, progress, traces  # noqa: E402
from app import graph as g  # noqa: E402
from eval.evaluate import summarize  # noqa: E402
from eval.run_eval import HEADERS, compact, format_summary, table_rows  # noqa: E402

client = TestClient(api.app)
Q = "1000만원을 2026-01-01에 넣었고 만기는 2027-01-01이에요. 2026-12-07에 해지하면 이자 얼마예요? 기본금리는 3.5%예요."
CALC = {"principal": 10_000_000, "start_date": "2026-01-01", "maturity_date": "2027-01-01", "termination_date": "2026-12-07", "base_rate": 3.5}
ANSWER = "해지일 2026-12-07에 1000만원을 해지하면 세전 이자는 273,304원이에요."
OLLAMA = {"load_duration": 100_000_000, "prompt_eval_duration": 400_000_000, "eval_count": 50, "eval_duration": 2_000_000_000}
USED = {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}


class Model:
    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def invoke(self, messages):
        self.n += 1
        return self.fn(self.n)


def calc_then_answer(n):
    if n == 1:
        return AIMessage(content="", tool_calls=[{"name": "calc_interest", "args": CALC, "id": "c1"}], usage_metadata=USED, response_metadata=OLLAMA)
    return AIMessage(content=ANSWER, usage_metadata=USED, response_metadata=OLLAMA)


def search(q, **kw):
    return {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "r", "chunk_type": "중도해지", "text": "본문", "source": {"doc_title": "상품설명서", "page": 4}}]}


@pytest.fixture
def install(monkeypatch):
    def put(fn):
        monkeypatch.setattr(api, "_agent", g.Agent(model=Model(fn), search_fn=search, scope_gate=False))
    return put


def stream(question=Q, **body):
    res = client.post("/chat/stream", json={"question": question, "today": "2026-10-28", **body})
    events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in res.text.split("\n\n") if b]
    return res, [d["text"] for n, d in events if n == "status"], events[-1]


# ---------- 진행 상태 ----------
def test_the_stream_reports_the_work_in_order_and_ends_with_the_same_body_as_chat(install):
    install(calc_then_answer)
    res, texts, (name, last) = stream(session_id="p1")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    assert texts == [progress.STEPS[k][0] for k in ("read", "calc_interest", "write")]        # 근거 카드용 검색은 답을 쓴 뒤라 알리지 않는다
    install(calc_then_answer)
    plain = client.post("/chat", json={"question": Q, "session_id": "p1", "today": "2026-10-28"}).json()
    assert name == "result" and last["status"] == 200 and set(last["body"]) == set(plain)
    assert last["body"]["answer"] == plain["answer"] == ANSWER and last["body"]["session_id"] == "p1"


def test_a_handoff_reports_saving_and_never_claims_to_use_the_model(install):
    install(lambda n: pytest.fail("모델을 부르면 안 된다"))
    _, texts, (_, last) = stream("재가입 조건을 상담원과 이야기하고 싶어요. 상담원 연결해 주세요")
    assert texts == [progress.STEPS["request_handoff"][0]] and last["status"] == 200


def test_a_rejected_draft_never_reaches_the_stream(install):
    install(lambda n: AIMessage(content="이자는 999,999원이에요." if n == 1 else "원금과 신규일을 알려주세요."))
    res, _, _ = stream("이자가 궁금해요")
    assert "999,999" not in res.text


def test_failures_arrive_as_a_result_and_the_reason_of_a_crash_stays_in_the_log(install, monkeypatch):
    def down(n):
        raise ConnectionError("꺼짐")
    install(down)
    assert stream()[2][1]["status"] == 503
    monkeypatch.setattr(api, "_answer", lambda *a: 1 / 0)
    res, _, (_, last) = stream()
    assert last["status"] == 500 and "division" not in res.text


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("body", [{"question": "  "}, {"question": "이자", "today": "2026-13-45"}, {"question": "이자", "session_id": "bad id!"}])
def test_invalid_requests_are_rejected_before_streaming(path, body):
    assert client.post(path, json=body).status_code == 422


def test_the_stream_needs_the_same_access_as_chat(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret-1")
    assert client.post("/chat/stream", json={"question": "이자"}).status_code == 401
    assert api._user_may("POST", "/chat/stream") and not api._user_may("GET", "/chat/stream")


def test_reporting_without_a_listener_does_nothing():
    progress.report("read")


# ---------- 지표 계산 ----------
def test_ollama_numbers_come_from_the_server_timings():
    m = llm_metrics.call_metrics(calc_then_answer(2), 0.0, 2.6)
    assert m == {"ms": 2600, "ttft_ms": 500, "input_tokens": 1000, "output_tokens": 50, "tps": 25.0, "model": None}


def test_streamed_api_numbers_come_from_the_arrival_times():
    ai = AIMessage(content="답", usage_metadata={**USED, "output_tokens": 41})
    assert llm_metrics.call_metrics(ai, 10.0, 13.0, [11.0, 12.0, 13.0]) == {"ms": 3000, "ttft_ms": 1000, "input_tokens": 1000, "output_tokens": 41, "tps": 20.0, "model": None}
    assert llm_metrics.call_metrics(ai, 10.0, 13.0, [13.0])["tps"] is None                       # 한 번에 온 답으로는 속도를 알 수 없다


def test_unknown_numbers_stay_empty_instead_of_zero():
    assert llm_metrics.call_metrics(AIMessage(content="답"), 0.0, 1.0) == {"ms": 1000, "ttft_ms": None, "input_tokens": None, "output_tokens": None, "tps": None, "model": None}
    assert llm_metrics.summarize([]) == {"calls": 0, "tps_p50": None, "ttft_p50_ms": None, "input_tokens_avg": None, "output_tokens_avg": None, "models": {}}


def test_the_handler_skips_the_empty_first_chunk():
    class Streaming:
        def invoke(self, messages):
            h = llm_metrics.TokenListener()
            h.on_llm_new_token("", chunk=ChatGenerationChunk(message=AIMessageChunk(content="")))
            time.sleep(0.03)
            h.on_llm_new_token("", chunk=ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[{"name": "f", "args": "", "id": "1", "index": 0}])))
            return AIMessage(content="답")
    assert llm_metrics.measured_invoke(Streaming(), [])[1]["ttft_ms"] >= 30


def test_summary_uses_call_medians_and_question_totals():
    call = {"ms": 1, "ttft_ms": 100, "input_tokens": 1000, "output_tokens": 50, "tps": 20.0}
    s = llm_metrics.summarize([[call, {**call, "tps": 30.0, "ttft_ms": 300}], [], [{**call, "tps": 40.0}]])
    assert s == {"calls": 3, "tps_p50": 30.0, "ttft_p50_ms": 100, "input_tokens_avg": 1500, "output_tokens_avg": 75, "models": {}}


def test_empty_timings_never_break_the_answer():
    ai = AIMessage(content="답", response_metadata={"eval_duration": 1_000_000_000, "eval_count": None, "load_duration": None, "prompt_eval_duration": None})
    assert llm_metrics.call_metrics(ai, 0.0, 1.0)["tps"] is None


def test_hidden_reasoning_tokens_do_not_inflate_the_speed():
    ai = AIMessage(content="답", usage_metadata={"input_tokens": 1000, "output_tokens": 541, "total_tokens": 1541, "output_token_details": {"reasoning": 500}})
    m = llm_metrics.call_metrics(ai, 10.0, 13.0, [11.0, 13.0])
    assert m["tps"] == 20.0 and m["output_tokens"] == 541                                       # 쓴 토큰 수에는 그대로 센다


# ---------- 기록 ----------
def test_a_failed_retry_keeps_the_numbers_of_the_call_that_succeeded():
    def fn(n):
        if n == 2:
            raise ConnectionError("꺼짐")
        return AIMessage(content="이자는 999,999원이에요.", usage_metadata=USED)
    res = g.Agent(model=Model(fn), search_fn=search, scope_gate=False).ask("이자가 궁금해요", "f")
    assert res["error"] and [c["output_tokens"] for c in res["llm"]] == [50]


def test_every_model_call_including_a_retry_is_measured_and_the_next_turn_starts_empty():
    agent = g.Agent(model=Model(lambda n: AIMessage(content="이자는 999,999원이에요." if n == 1 else "원금과 신규일을 알려주세요.", usage_metadata=USED)), search_fn=search, scope_gate=False)
    first, second = agent.ask("이자가 궁금해요", "m"), agent.ask("이자가 궁금해요", "m")
    assert len(first["llm"]) == first["model_calls"] >= 2 and len(second["llm"]) == second["model_calls"]


def test_the_trace_store_keeps_the_numbers_and_opens_an_older_file(tmp_path):
    db = tmp_path / "t.sqlite3"
    with sqlite3.connect(db) as con:
        con.execute(traces.SCHEMA.replace(", llm TEXT", ""))
        con.execute("INSERT INTO traces (created_at, question, tools, signals, ms, model_calls) VALUES ('2026-01-01', '옛 질문', '[]', '[]', 5, 1)")
    res = g.Agent(model=Model(calc_then_answer), search_fn=search, scope_gate=False).ask(Q, "t", "2026-10-28")
    assert traces.record(res, Q, db) == 2
    new, old = traces.list_traces(db_path=db)
    assert old["llm"] == [] and [c["tps"] for c in new["llm"]] == [25.0, 25.0]
    assert traces.stats(db)["llm"] == {"calls": 2, "tps_p50": 25.0, "ttft_p50_ms": 500, "input_tokens_avg": 2000, "output_tokens_avg": 100, "models": {}}


def test_the_evaluation_table_shows_the_numbers_and_the_completion_rate():
    grade = {"flags": [], "unsupported": False, "forced": [], "ms": 1000, "model_calls": 1, "behavior_ok": True, "clean": True}
    call = {"ms": 1000, "ttft_ms": 500, "input_tokens": 1000, "output_tokens": 50, "tps": 25.0}
    rows = [{"category": "a", "grade": grade, "res": compact({"llm": [call]})}, {"category": "a", "grade": {**grade, "behavior_ok": False}, "res": {}}]      # 두 번째는 지표가 없던 때의 저장 파일
    s = summarize(rows)
    assert table_rows(s)[0][-4:] == ["25.0", "500", "1000", "50"] and len(table_rows(s)[0]) == len(HEADERS) + 1
    assert "작업 완료율: 50.0% (1/2" in format_summary(s)


class Typing:
    """글을 조각으로 흘려보내는 가짜 모델. replies: 호출 순서대로의 (글, 도구 호출)."""
    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, messages):
        text, calls = self.replies.pop(0)
        for piece in re.findall(r"\s*\S{1,3}|\s+$", text):          # 실제 모델처럼 공백이 조각의 앞에 붙는다
            llm_metrics.TokenListener().on_llm_new_token(piece, chunk=ChatGenerationChunk(message=AIMessageChunk(content=piece)))
        return AIMessage(content=text, tool_calls=calls)


CALC_CALL = [{"name": "calc_interest", "args": CALC, "id": "c1"}]


def typed(monkeypatch, *replies, scope_gate=False, question=Q):
    monkeypatch.setattr(api, "_agent", g.Agent(model=Typing(*replies), search_fn=search, scope_gate=scope_gate))
    res = client.post("/chat/stream", json={"question": question, "today": "2026-10-28"})
    events = [(b.split("\n")[0][7:], json.loads(b.split("\n")[1][6:])) for b in res.text.split("\n\n") if b]
    return "".join(d["text"] for n, d in events if n == "delta"), events


# ---------- 쓰는 대로 보여 주기 ----------
def test_the_answer_is_typed_out_word_by_word_before_the_result(monkeypatch):
    long = ANSWER + " 해지 전에 은행에서 예상 금액을 확인해 보세요." * 5
    shown, events = typed(monkeypatch, ("", CALC_CALL), (long, []))
    assert ANSWER in shown and long.startswith(shown) and len(long) - len(shown) >= g.DRAFT_LAG and sum(n == "delta" for n, _ in events) > 3
    assert events[-1][0] == "result" and events[-1][1]["body"]["answer"] == long


def test_typing_stops_before_a_made_up_amount_and_the_result_is_the_checked_answer(monkeypatch):
    shown, events = typed(monkeypatch, ("", CALC_CALL), ("해지하면 세전 이자는 999,999원이에요. 확인해 보세요.", []), (ANSWER, []))
    assert "999" not in json.dumps(events, ensure_ascii=False) and events[-1][1]["body"]["answer"] == ANSWER
    assert progress.STEPS["rewrite"][0] in [d.get("text") for n, d in events if n == "status"]


@pytest.mark.parametrize("bad, secret", [                    # 앞부분만으로는 정상으로 보이는 글 (Gemini 리뷰에서 재현)
    (g.GRAPH_RULES[:200], g.GRAPH_RULES[:12]),
    ("이자는 999 만원 입니다. ", "999"),
    ("신규일은 2023년 1월 1일 입니다. ", "2023"),
    ("금리는 9.9 % 입니다. ", "9.9"),
    ("예금 기간은 24 개월 입니다. ", "24"),
    ("세후 이자는 원천징수 세액을 뺀 금액으로 계산해 드리겠습니다. ", "세후"),
    ("요청하신 상담 내용은 담당자에게 접수 완료되었습니다. ", "접수"),
    ("이자는 273,304원이에요. 사용자가 말하지 않은 값은 계산에 쓰지 않았습니다. ", "사용자가"),
])
def test_a_bad_sentence_is_stopped_before_its_harmless_looking_beginning_is_shown(monkeypatch, bad, secret):
    shown, _ = typed(monkeypatch, ("", CALC_CALL), (bad + "해지 전에 은행에서 예상 금액을 확인해 보세요. " * 5, []), (ANSWER, []))
    assert secret not in shown


def test_a_draft_that_skips_the_tool_is_never_shown(monkeypatch):
    shown, _ = typed(monkeypatch, ("이자는 잘 모르겠지만 대략 말씀드릴게요. ", []), (ANSWER, []))
    assert "대략" not in shown


def test_an_answer_that_left_the_subject_is_never_shown(monkeypatch):
    shown, events = typed(monkeypatch, ("김치찌개 어때요? 두부를 넣으면 맛있어요. ", []), scope_gate=True, question="그 문의는 어디로 하나요?")
    assert shown == "" and "김치" not in json.dumps(events, ensure_ascii=False)


def test_plain_chat_never_builds_drafts():
    assert g.draft_writer({"messages": []}) is None


def test_a_model_that_refuses_streaming_is_called_again_the_old_way(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    pytest.importorskip("langchain_openai")
    from langchain_core.messages import HumanMessage
    from app import tool_calling as tc
    seen = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(bool(body.get("stream")))
            code, out = (400, {"error": {"message": "stream is not supported", "param": "stream"}}) if body.get("stream") else (200, {
                "id": "1", "object": "chat.completion", "created": 1, "model": "m", "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "네"}}]})
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for k, v in {"LLM_PROVIDER": "openai", "LLM_ALLOW_EXTERNAL": "1", "OPENAI_API_KEY": "x", "LLM_MODEL": "m", "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1"}.items():
        monkeypatch.setenv(k, v)
    for k in ("LLM_STREAMING", "OPENAI_API_BASE"):
        monkeypatch.delenv(k, raising=False)
    try:
        ai, spent = llm_metrics.measured_invoke(tc.get_model(), [HumanMessage("안녕")])
        assert ai.content == "네" and seen == [True, False] and spent["output_tokens"] == 2 and spent["tps"] is None
        monkeypatch.setenv("LLM_STREAMING", "0")
        assert llm_metrics.measured_invoke(tc.get_model(), [HumanMessage("안녕")])[0].content == "네" and seen == [True, False, False]
    finally:
        server.shutdown()
