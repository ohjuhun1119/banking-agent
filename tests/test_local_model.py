"""내 컴퓨터의 모델을 먼저 쓰고 안 되면 API로 넘기는 규칙 (app/local_model.py). 가짜 서버 두 개로 실제 HTTP를 주고받는다."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("langchain_openai")
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from app import graph as g, llm_metrics, local_model, progress, tool_calling as tc, usage  # noqa: E402

LONG = "정기예금 이자는 은행에서 확인해 주세요. " * 12


class Server:
    """OpenAI 호환 가짜 서버. mode: ok · loading(모델을 올리는 중) · wrong_key · cut(답하다가 끊김) · slow(gate가 열릴 때까지 답하지 않음)."""

    def __init__(self, name, text):
        self.mode, self.calls, self.bodies, self.gate, self.started = "ok", 0, [], threading.Event(), threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, code, body, kind="application/json"):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if outer.mode in ("vllm", "asleep"):                       # Modal: 키가 없으면 깨어나지도 않는다
                    ok = self.headers.get("Authorization") == "Bearer k"
                    return self.reply((200 if outer.mode == "vllm" else 503) if ok else 401, b"")
                self.reply(200, json.dumps({"status": "ok", "loaded": outer.mode != "loading"}).encode())

            def do_POST(self):
                outer.bodies.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
                outer.calls += 1
                outer.started.set()
                if outer.mode == "wrong_key":
                    return self.reply(401, b'{"error": {"message": "wrong key"}}')
                if outer.mode == "slow":
                    outer.gate.wait(10)
                words = text.split(" ")
                pieces = [w + " " for w in words[:-1]] + [words[-1]]
                if outer.mode == "cut":
                    pieces = pieces[:len(pieces) * 2 // 3]
                line = lambda delta, end=None: "data: " + json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 1, "model": name,      # noqa: E731
                                                                     "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}) + "\n\n"
                out = "".join(line({"role": "assistant", "content": p}) for p in pieces)
                if outer.mode == "cut":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", "999999")          # 약속한 길이를 다 보내지 않고 끊는다
                    self.end_headers()
                    self.wfile.write(out.encode())
                    self.close_connection = True
                    return
                self.reply(200, (out + line({}, "stop") + "data: [DONE]\n\n").encode(), "text/event-stream")

            def log_message(self, *a):
                pass
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def servers(monkeypatch, tmp_path):
    mac, api = Server("mac-model", LONG), Server("api-model", LONG.replace("은행", "하나은행"))
    for k, v in {"LLM_PROVIDER": "openai", "LLM_ALLOW_EXTERNAL": "1", "OPENAI_API_KEY": "x", "LLM_MODEL": "api-model", "OPENAI_BASE_URL": api.url,
                 "LOCAL_MODEL_URL": mac.url, "LOCAL_MODEL_KEY": "k"}.items():
        monkeypatch.setenv(k, v)
    for k in ("LLM_STREAMING", "OPENAI_API_BASE", "LLM_DAILY_CALL_LIMIT", "USER_DAILY_CALL_LIMIT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(usage, "DB_PATH", tmp_path / "usage.sqlite3")
    yield mac, api
    for s in (mac, api):
        s.gate.set()
        s.http.shutdown()


def ask(model, on_text=None, text="이자 알려줘"):
    ai, spent = llm_metrics.measured_invoke(model, [HumanMessage(text)], on_text)
    return ai.content, spent


def test_the_mac_answers_first_and_costs_no_api_call(servers):
    mac, api = servers
    text, spent = ask(tc.get_model())
    assert text == LONG and spent["model"] == "mac-model" and (mac.calls, api.calls, usage.used()) == (1, 0, 0)


def test_without_the_address_only_the_api_is_used(servers, monkeypatch):
    mac, api = servers
    monkeypatch.setenv("LOCAL_MODEL_URL", "")
    assert ask(tc.get_model())[1]["model"] == "api-model" and mac.calls == 0 and usage.used() == 1


def test_a_vllm_server_says_it_is_ready_with_an_empty_reply(servers):
    mac, api = servers
    mac.mode = "vllm"
    assert ask(tc.get_model())[1]["model"] == "mac-model" and (mac.calls, api.calls) == (1, 0)


@pytest.mark.parametrize("mode", ["loading", "wrong_key", "cut", "off", "asleep"])
def test_when_the_mac_fails_the_api_answers_and_the_mac_rests(servers, mode, monkeypatch):
    mac, api = servers
    mac.mode = mode
    if mode == "off":
        monkeypatch.setenv("LOCAL_MODEL_URL", "http://127.0.0.1:9/v1")
    model = tc.get_model()
    text, spent = ask(model)
    assert "하나은행" in text and spent["model"] == "api-model" and usage.used() == 1
    tried = mac.calls
    mac.mode = "ok"
    assert ask(model)[1]["model"] == "api-model" and mac.calls == tried          # 쉬는 동안은 묻지도 않는다


def test_the_mac_is_used_again_after_the_rest(servers, monkeypatch):
    mac, api = servers
    monkeypatch.setattr(local_model, "REST", 0.2)
    mac.mode, model = "loading", tc.get_model()
    assert ask(model)[1]["model"] == "api-model"
    mac.mode = "ok"
    time.sleep(0.3)
    assert ask(model)[1]["model"] == "mac-model"


def test_a_slow_mac_finishes_its_answer_and_then_rests(servers, monkeypatch):
    monkeypatch.setattr(local_model, "SLOW", 0.0)
    model = tc.get_model()
    assert [ask(model)[1]["model"] for _ in range(2)] == ["mac-model", "api-model"]


def test_a_question_that_arrives_while_the_mac_is_busy_goes_to_the_api(servers):
    mac, api = servers
    mac.mode, model, first = "slow", tc.get_model(), []
    t = threading.Thread(target=lambda: first.append(ask(model)))
    t.start()
    assert mac.started.wait(5)
    assert ask(model)[1]["model"] == "api-model"
    mac.gate.set()
    t.join(10)
    assert first[0][1]["model"] == "mac-model" and mac.calls == 1
    assert ask(model)[1]["model"] == "mac-model"                                # 바빴던 것은 실패가 아니라 쉬지 않는다


def test_a_cut_answer_is_erased_on_the_screen_and_written_again_from_the_start(servers):
    mac, api = servers
    mac.mode, seen = "cut", []
    token = progress.listener.set(lambda name, data: seen.append((name, data)))
    try:
        text, spent = ask(tc.get_model(), g.draft_writer({"messages": [HumanMessage("안녕하세요")]}, False))
    finally:
        progress.listener.reset(token)
    at = [n for n, _ in seen].index("status")
    before, after = ("".join(d["text"] for n, d in part if n == "delta") for part in (seen[:at], seen[at:]))
    assert seen[at][1]["text"] == progress.STEPS["switch"][0] and before and LONG.startswith(before)
    assert after and text.startswith(after) and spent["model"] == "api-model"


def test_the_limits_count_users_always_and_the_total_only_for_the_api(servers, monkeypatch):
    mac, api = servers
    monkeypatch.setenv("LLM_DAILY_CALL_LIMIT", "1")
    monkeypatch.setenv("USER_DAILY_CALL_LIMIT", "3")
    model = tc.get_model()
    token = usage.current_user.set(7)
    try:
        ask(model)
        mac.mode = "wrong_key"
        ask(model)                                                             # Mac 실패 → API: 사용자는 한 번만 센다
        assert usage.used() == 1
        with pytest.raises(tc.BudgetExceeded, match="모델 사용 한도"):
            ask(model)
        with pytest.raises(tc.BudgetExceeded, match="이용 한도"):
            ask(model)
    finally:
        usage.current_user.reset(token)
    assert (mac.calls, api.calls) == (2, 1)


def test_only_the_mac_model_gets_the_extra_note(servers):
    mac, api = servers
    model, msgs = tc.get_model(), [SystemMessage("규칙"), HumanMessage("이자")]
    llm_metrics.measured_invoke(model, msgs)
    mac.mode = "wrong_key"
    llm_metrics.measured_invoke(model, msgs)
    first = [json.loads(s.bodies[0])["messages"][0]["content"] for s in (mac, api)]
    assert first == ["규칙\n" + local_model.NOTE, "규칙"] and msgs[0].content == "규칙"


def test_personal_details_are_masked_before_both_models(servers):
    mac, api = servers
    model = tc.get_model()
    ask(model, text="제 번호는 010-1234-5678이에요")
    mac.mode = "wrong_key"
    ask(model, text="제 번호는 010-1234-5678이에요")
    assert mac.bodies and api.bodies and "1234-5678" not in "".join(mac.bodies + api.bodies)
