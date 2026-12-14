"""계정 핵심: 초대 코드 가입, 비밀번호 해시, 세션, 로그인 잠금, 계정 정지. 시간은 now 인자로 고정해 시험한다."""
import datetime as dt
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import accounts  # noqa: E402

T0 = dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.timezone.utc)


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "accounts.sqlite3"
    monkeypatch.setenv("ACCOUNTS_DB", str(path))
    return path


def test_accounts_are_off_unless_the_db_is_configured(monkeypatch):
    monkeypatch.delenv("ACCOUNTS_DB", raising=False)
    assert accounts.enabled() is False


def test_the_password_is_stored_as_a_salted_hash_and_verified(db):
    a, b = accounts.hash_password("pass-word-1"), accounts.hash_password("pass-word-1")
    assert "pass-word-1" not in a and a != b                      # 같은 비밀번호도 salt가 달라 해시가 다르다
    assert accounts.verify_password("pass-word-1", a) and not accounts.verify_password("pass-word-2", a)


def test_signup_needs_a_valid_single_use_invite_code(db):
    code = accounts.create_invite(now=T0)
    uid = accounts.signup("alice", "pass-word-1", code, now=T0)
    assert isinstance(uid, int)
    with pytest.raises(accounts.AccountError):                    # 같은 코드로 두 번 가입할 수 없다
        accounts.signup("bob", "pass-word-1", code, now=T0)
    with pytest.raises(accounts.AccountError):
        accounts.signup("bob", "pass-word-1", "not-a-code", now=T0)


def test_an_expired_invite_is_refused_and_codes_are_stored_hashed(db):
    code = accounts.create_invite(days=7, now=T0)
    with pytest.raises(accounts.AccountError):
        accounts.signup("alice", "pass-word-1", code, now=T0 + dt.timedelta(days=8))
    raw = sqlite3.connect(db).execute("select * from invites").fetchall()
    assert code not in str(raw)                                   # DB에는 코드 원문이 없다


@pytest.mark.parametrize("name,pw", [("ab", "pass-word-1"), ("Alice", "pass-word-1"), ("a b c", "pass-word-1"), ("alice", "short")])
def test_bad_usernames_and_short_passwords_are_refused(db, name, pw):
    code = accounts.create_invite(now=T0)
    with pytest.raises(accounts.AccountError):
        accounts.signup(name, pw, code, now=T0)


def test_a_taken_username_is_refused_without_burning_the_code(db):
    accounts.signup("alice", "pass-word-1", accounts.create_invite(now=T0), now=T0)
    code = accounts.create_invite(now=T0)
    with pytest.raises(accounts.AccountError):
        accounts.signup("alice", "pass-word-2", code, now=T0)
    accounts.signup("alice2", "pass-word-2", code, now=T0)         # 코드는 아직 살아 있다


def test_login_returns_a_token_that_maps_back_to_the_user_until_logout_or_expiry(db):
    accounts.signup("alice", "pass-word-1", accounts.create_invite(now=T0), now=T0)
    token = accounts.login("alice", "pass-word-1", "1.2.3.4", now=T0)
    user = accounts.user_for_token(token, now=T0)
    assert user["username"] == "alice" and user["role"] == "user"
    assert accounts.user_for_token(token, now=T0 + dt.timedelta(days=8)) is None
    accounts.logout(token)
    assert accounts.user_for_token(token, now=T0) is None
    assert token not in str(sqlite3.connect(db).execute("select * from sessions").fetchall())   # 토큰도 해시로만 저장


def test_wrong_password_and_unknown_user_give_the_same_error(db):
    accounts.signup("alice", "pass-word-1", accounts.create_invite(now=T0), now=T0)
    msgs = set()
    for name in ("alice", "nobody"):
        with pytest.raises(accounts.AccountError) as e:
            accounts.login(name, "wrong-password", "1.2.3.4", now=T0)
        msgs.add(str(e.value))
    assert len(msgs) == 1


def test_five_failures_lock_the_login_for_fifteen_minutes(db):
    accounts.signup("alice", "pass-word-1", accounts.create_invite(now=T0), now=T0)
    for _ in range(5):
        with pytest.raises(accounts.AccountError):
            accounts.login("alice", "bad-password", "1.2.3.4", now=T0)
    with pytest.raises(accounts.LockedError):                      # 맞는 비밀번호도 잠금 중에는 거부
        accounts.login("alice", "pass-word-1", "1.2.3.4", now=T0 + dt.timedelta(minutes=1))
    assert accounts.login("alice", "pass-word-1", "1.2.3.4", now=T0 + dt.timedelta(minutes=16))
    assert accounts.login("alice", "pass-word-1", "9.9.9.9", now=T0 + dt.timedelta(minutes=1))   # 다른 IP는 영향 없음


def test_disabling_a_user_ends_existing_sessions_and_blocks_login(db):
    accounts.signup("alice", "pass-word-1", accounts.create_invite(now=T0), now=T0)
    token = accounts.login("alice", "pass-word-1", "1.2.3.4", now=T0)
    accounts.disable("alice")
    assert accounts.user_for_token(token, now=T0) is None
    with pytest.raises(accounts.AccountError):
        accounts.login("alice", "pass-word-1", "1.2.3.4", now=T0)


def test_admin_creation_and_password_reset(db):
    accounts.create_user("boss", "admin-pass-1", "admin")
    token = accounts.login("boss", "admin-pass-1", "1.2.3.4", now=T0)
    assert accounts.user_for_token(token, now=T0)["role"] == "admin"
    accounts.set_password("boss", "new-admin-pass")
    assert accounts.user_for_token(token, now=T0) is None          # 재설정하면 기존 세션은 끊긴다
    assert accounts.login("boss", "new-admin-pass", "1.2.3.4", now=T0)
    assert [u["username"] for u in accounts.list_users()] == ["boss"]
