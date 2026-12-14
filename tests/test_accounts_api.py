"""계정 모드 API: 로그인 · 가입 · 로그아웃과 경로별 권한. ACCOUNTS_DB가 없으면 기존 접근 키 시험(test_access_key.py)이 그대로 적용된다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from app import accounts, api  # noqa: E402

CALC = {"principal": 10_000_000, "start": "2026-01-01", "maturity": "2027-01-01", "terminated": "2026-05-31", "base_rate": 0.03}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCOUNTS_DB", str(tmp_path / "a.sqlite3"))
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("CHAT_LOG_DB", str(tmp_path / "log.sqlite3"))


def new_client():
    return TestClient(api.app, follow_redirects=False)


def logged_in(username="alice", role="user"):
    accounts.create_user(username, "pass-word-1", role)
    c = new_client()
    r = c.post("/login", data={"username": username, "password": "pass-word-1"})
    assert r.status_code == 303 and "sid" in c.cookies
    return c


def test_without_login_pages_redirect_and_apis_return_401(env):
    c = new_client()
    assert c.get("/").status_code == 303 and c.get("/").headers["location"] == "/login"
    assert c.get("/debug").status_code == 303
    assert c.post("/chat", json={"question": "안녕"}).status_code == 401
    assert c.get("/api/me").status_code == 401
    assert c.get("/health").status_code == 200 and c.get("/login").status_code == 200


def test_login_sets_a_strict_httponly_cookie_and_me_returns_the_user(env):
    accounts.create_user("alice", "pass-word-1")
    c = new_client()
    r = c.post("/login", data={"username": "alice", "password": "pass-word-1"}, headers={"x-forwarded-proto": "https"})
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" in cookie
    assert logged_in("bob").get("/api/me").json() == {"username": "bob", "role": "user"}     # (https 표시 쿠키는 http 시험 클라이언트가 보내지 않아 따로 로그인)


def test_a_wrong_password_shows_one_generic_message_and_five_failures_lock(env):
    accounts.create_user("alice", "pass-word-1")
    c = new_client()
    bodies = {c.post("/login", data={"username": u, "password": "bad-password"}).text for u in ("alice", "nobody")}
    assert all("아이디 또는 비밀번호가 맞지 않습니다" in b for b in bodies)
    for _ in range(4):
        c.post("/login", data={"username": "alice", "password": "bad-password"})
    assert c.post("/login", data={"username": "alice", "password": "pass-word-1"}).status_code == 429


def test_signup_with_an_invite_code_logs_the_new_user_in_and_burns_the_code(env):
    code = accounts.create_invite()
    c = new_client()
    r = c.post("/signup", data={"username": "newbie", "password": "pass-word-1", "code": code})
    assert r.status_code == 303 and c.get("/api/me").json()["username"] == "newbie"
    r2 = new_client().post("/signup", data={"username": "other", "password": "pass-word-1", "code": code})
    assert r2.status_code == 400 and "초대 코드" in r2.text


def test_a_user_reaches_the_service_endpoints_but_not_the_developer_ones(env):
    c = logged_in()
    assert c.get("/").status_code == 200
    assert c.post("/api/calc", json=CALC).status_code != 403
    assert c.get("/api/chunks/does-not-exist").status_code != 403
    for method, path in [("get", "/debug"), ("get", "/api/chunks"), ("post", "/api/search"), ("get", "/api/status"), ("post", "/api/agent/ask"), ("get", "/api/tools/spec")]:
        assert getattr(c, method)(path).status_code == 403, path


def test_an_admin_reaches_the_developer_endpoints(env):
    c = logged_in("boss", "admin")
    assert c.get("/debug").status_code == 200
    assert c.get("/api/chunks").status_code != 403


def test_logout_ends_the_session_and_a_disabled_user_is_cut_off(env):
    c = logged_in()
    assert c.post("/logout").status_code == 303
    assert c.get("/api/me").status_code == 401
    c2 = logged_in("bob")
    accounts.disable("bob")
    assert c2.get("/api/me").status_code == 401


def test_the_old_api_key_header_still_works_as_an_operator_key(env, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret-1")
    c = new_client()
    assert c.get("/api/chunks").status_code == 401
    assert c.get("/api/chunks", headers={"X-API-Key": "secret-1"}).status_code != 401
    assert c.get("/api/chunks", headers={"X-API-Key": "wrong"}).status_code == 401
