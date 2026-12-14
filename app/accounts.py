"""사용자 계정: 초대 코드 가입, 비밀번호(scrypt 해시), 서버 세션, 로그인 잠금. ACCOUNTS_DB를 정했을 때만 계정 모드다 (안 정하면 기존 접근 키 방식).

코드 · 세션 토큰은 DB에 sha256 해시만 둔다. 운영은 서버에서 `python -m app.users`로 한다.
shortcut: SQLite 한 서버 전제, 잠금은 아이디+IP별 횟수만 센다 (분산 공격 방어 없음). 서버를 늘리거나 공개 가입이 필요하면 그때 바꾼다.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path

SESSION_DAYS = 7
MAX_FAILS, LOCK_MINUTES = 5, 15
_USERNAME = re.compile(r"[a-z0-9_]{3,32}")
_BAD_LOGIN = "아이디 또는 비밀번호가 맞지 않습니다."


class AccountError(Exception):
    """사용자에게 그대로 보여 줘도 되는 문구를 담는다."""


class LockedError(AccountError):
    pass


def enabled() -> bool:
    return bool((os.environ.get("ACCOUNTS_DB") or "").strip())


def _now(now: dt.datetime | None) -> dt.datetime:
    return now or dt.datetime.now(dt.timezone.utc)


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).isoformat(timespec="seconds")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _connect() -> sqlite3.Connection:
    path = Path(os.environ["ACCOUNTS_DB"])
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("pragma foreign_keys = on")
    con.executescript("""
        create table if not exists users(id integer primary key, username text unique not null, password_hash text not null,
            role text not null default 'user', disabled integer not null default 0, created_at text not null);
        create table if not exists invites(code_hash text primary key, expires_at text not null, used_by integer, used_at text);
        create table if not exists sessions(token_hash text primary key, user_id integer not null references users(id), expires_at text not null);
        create table if not exists attempts(key text not null, at text not null);
        create index if not exists attempts_key on attempts(key, at);""")
    return con


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    return f"scrypt${salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, want = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()
    except ValueError:
        return False
    return hmac.compare_digest(got, want)


_DUMMY = None


def _dummy_hash() -> str:
    global _DUMMY
    _DUMMY = _DUMMY or hash_password("dummy-password")
    return _DUMMY


def _check_new(username: str, password: str) -> None:
    if not _USERNAME.fullmatch(username):
        raise AccountError("아이디는 영문 소문자 · 숫자 · _ 로 3~32자여야 합니다.")
    if not 8 <= len(password) <= 128:
        raise AccountError("비밀번호는 8자 이상 128자 이하여야 합니다.")


def create_invite(days: int = 7, now: dt.datetime | None = None) -> str:
    code = secrets.token_urlsafe(12)
    with closing(_connect()) as con, con:
        con.execute("insert into invites(code_hash, expires_at) values (?, ?)", (_sha(code), _iso(_now(now) + dt.timedelta(days=days))))
    return code


def create_user(username: str, password: str, role: str = "user", now: dt.datetime | None = None) -> int:
    _check_new(username, password)
    try:
        with closing(_connect()) as con, con:
            return con.execute("insert into users(username, password_hash, role, created_at) values (?, ?, ?, ?)",
                               (username, hash_password(password), role, _iso(_now(now)))).lastrowid
    except sqlite3.IntegrityError:
        raise AccountError("이미 사용 중인 아이디입니다.") from None


def signup(username: str, password: str, code: str, now: dt.datetime | None = None) -> int:
    """초대 코드로 가입한다. 아이디가 겹치면 코드는 쓰지 않은 채로 둔다."""
    _check_new(username, password)
    t = _now(now)
    with closing(_connect()) as con, con:
        row = con.execute("select 1 from invites where code_hash = ? and used_at is null and expires_at > ?", (_sha(code.strip()), _iso(t))).fetchone()
        if row is None:
            raise AccountError("초대 코드가 올바르지 않거나 만료되었습니다.")
        try:
            uid = con.execute("insert into users(username, password_hash, role, created_at) values (?, ?, 'user', ?)",
                              (username, hash_password(password), _iso(t))).lastrowid
        except sqlite3.IntegrityError:
            raise AccountError("이미 사용 중인 아이디입니다.") from None
        con.execute("update invites set used_by = ?, used_at = ? where code_hash = ?", (uid, _iso(t), _sha(code.strip())))
        return uid


def login(username: str, password: str, ip: str, now: dt.datetime | None = None) -> str:
    t = _now(now)
    key = f"{username}|{ip}"
    with closing(_connect()) as con, con:
        since = _iso(t - dt.timedelta(minutes=LOCK_MINUTES))
        if con.execute("select count(*) from attempts where key = ? and at > ?", (key, since)).fetchone()[0] >= MAX_FAILS:
            raise LockedError(f"로그인 시도가 너무 많습니다. {LOCK_MINUTES}분 뒤에 다시 시도해 주세요.")
        user = con.execute("select id, password_hash, disabled from users where username = ?", (username,)).fetchone()
        ok = verify_password(password, user[1] if user else _dummy_hash())        # 없는 아이디도 같은 계산을 해 시간으로 구별되지 않게 한다
        if not (user and ok and not user[2]):
            con.execute("insert into attempts(key, at) values (?, ?)", (key, _iso(t)))
            con.commit()                                                           # 예외로 빠져나가면 되돌려지므로, 실패 횟수는 먼저 확정한다
            raise AccountError(_BAD_LOGIN)
        con.execute("delete from attempts where key = ?", (key,))
        token = secrets.token_urlsafe(32)
        con.execute("insert into sessions(token_hash, user_id, expires_at) values (?, ?, ?)", (_sha(token), user[0], _iso(t + dt.timedelta(days=SESSION_DAYS))))
        return token


def user_for_token(token: str, now: dt.datetime | None = None) -> dict | None:
    if not token or not enabled():
        return None
    with closing(_connect()) as con:
        row = con.execute("select u.id, u.username, u.role from sessions s join users u on u.id = s.user_id "
                          "where s.token_hash = ? and s.expires_at > ? and u.disabled = 0", (_sha(token), _iso(_now(now)))).fetchone()
    return {"id": row[0], "username": row[1], "role": row[2]} if row else None


def logout(token: str) -> None:
    with closing(_connect()) as con, con:
        con.execute("delete from sessions where token_hash = ?", (_sha(token),))


def _user_id(con, username: str) -> int:
    row = con.execute("select id from users where username = ?", (username,)).fetchone()
    if row is None:
        raise AccountError("없는 아이디입니다.")
    return row[0]


def disable(username: str) -> None:
    with closing(_connect()) as con, con:
        uid = _user_id(con, username)
        con.execute("update users set disabled = 1 where id = ?", (uid,))
        con.execute("delete from sessions where user_id = ?", (uid,))


def set_password(username: str, password: str) -> None:
    _check_new(username, password)
    with closing(_connect()) as con, con:
        uid = _user_id(con, username)
        con.execute("update users set password_hash = ? where id = ?", (hash_password(password), uid))
        con.execute("delete from sessions where user_id = ?", (uid,))


def list_users() -> list[dict]:
    with closing(_connect()) as con:
        return [{"username": r[0], "role": r[1], "disabled": bool(r[2]), "created_at": r[3]}
                for r in con.execute("select username, role, disabled, created_at from users order by id")]
