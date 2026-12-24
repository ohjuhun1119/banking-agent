"""사용자별 이력 · 세션 분리 · 사용자별 호출 상한. 핵심: 사용자 A는 B의 이력과 대화를 볼 수 없다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from app import accounts, api, history, usage  # noqa: E402
from app import graph as g  # noqa: E402


class Model:
    def invoke(self, messages):
        return AIMessage(content="약관을 확인해 보세요.")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCOUNTS_DB", str(tmp_path / "a.sqlite3"))
    monkeypatch.setenv("CHAT_LOG_DB", str(tmp_path / "log.sqlite3"))
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(api, "_agent", g.Agent(model=Model(), search_fn=lambda q, **k: {"status": "ok", "results": []}, scope_gate=False))


def login(name):
    accounts.create_user(name, "pass-word-1")
    c = TestClient(api.app, follow_redirects=False)
    assert c.post("/login", data={"username": name, "password": "pass-word-1"}).status_code == 303
    return c


def test_history_is_stored_per_user_and_each_user_sees_only_their_own(env):
    a, b = login("alice"), login("bob")
    a.post("/chat", json={"question": "앨리스의 질문 입니다", "session_id": "s1"})
    b.post("/chat", json={"question": "밥의 질문 입니다", "session_id": "s1"})        # 같은 session_id를 써도
    qa = [r["question"] for r in a.get("/api/history").json()["items"]]
    qb = [r["question"] for r in b.get("/api/history").json()["items"]]
    assert qa == ["앨리스의 질문 입니다"] and qb == ["밥의 질문 입니다"]


def test_the_user_id_comes_only_from_the_session_never_from_the_request(env):
    a, b = login("alice"), login("bob")
    a.post("/chat", json={"question": "앨리스의 질문 입니다"})
    r = b.get("/api/history", params={"user_id": 1, "username": "alice"})
    assert r.json()["items"] == []


def test_deleting_history_removes_only_my_rows(env):
    a, b = login("alice"), login("bob")
    a.post("/chat", json={"question": "앨리스의 질문 입니다"})
    b.post("/chat", json={"question": "밥의 질문 입니다"})
    assert a.delete("/api/history").json()["deleted"] == 1
    assert a.get("/api/history").json()["items"] == [] and len(b.get("/api/history").json()["items"]) == 1


def test_the_same_session_id_does_not_share_the_conversation_between_users(env):
    a, b = login("alice"), login("bob")
    seen = []
    orig = api._agent.ask
    api._agent.ask = lambda q, sid, today=None: (seen.append(sid), orig(q, sid, today))[1]
    ra = a.post("/chat", json={"question": "질문 하나 입니다", "session_id": "same"})
    rb = b.post("/chat", json={"question": "질문 하나 입니다", "session_id": "same"})
    assert seen[0] != seen[1]                                          # 서버 안에서는 사용자별로 다른 대화 칸
    assert ra.json()["session_id"] == rb.json()["session_id"] == "same"  # 화면에는 그대로 돌려준다


def test_the_operator_log_still_records_and_old_rows_survive_the_new_column(tmp_path, monkeypatch):
    import sqlite3
    path = tmp_path / "old.sqlite3"
    con = sqlite3.connect(path)
    con.execute("create table log(id integer primary key, at text not null, session_id text not null, question text not null, answer text not null, stop_reason text, ms integer)")
    con.execute("insert into log(at, session_id, question, answer) values ('2999-01-01T00:00:00', 's', '옛 질문', '옛 답')")
    con.commit(); con.close()
    monkeypatch.setenv("CHAT_LOG_DB", str(path))
    assert history.record("s2", "새 질문", "새 답", None, 1, user_id=7)
    assert len(history.recent()) == 2 and [r["question"] for r in history.recent_for(7)] == ["새 질문"]
    assert history.recent_for(8) == []                                  # 옛 줄(사용자 없음)은 누구에게도 보이지 않는다


def test_a_user_cap_blocks_that_user_only(monkeypatch):
    assert [usage.reserve_user(1, 2, "2026-12-14") for _ in range(3)] == [True, True, False]
    assert usage.reserve_user(2, 2, "2026-12-14") is True
    assert usage.reserve_user(1, 2, "2026-12-15") is True               # 다음 날은 다시 센다


def test_the_user_cap_applies_to_model_calls_made_for_that_user(monkeypatch):
    from app import tool_calling as tc
    monkeypatch.setenv("USER_DAILY_CALL_LIMIT", "1")
    monkeypatch.setenv("LLM_DAILY_CALL_LIMIT", "100")
    token = usage.current_user.set(5)
    try:
        tc._count_user([])
        with pytest.raises(tc.BudgetExceeded):
            tc._count_user([])
    finally:
        usage.current_user.reset(token)
    tc._count_user([])                                                  # 사용자 없는 호출(평가 · 로컬 개발)은 전체 상한만 받는다
