"""API 모델 하루 호출 상한: 돈이 나가는 모델 호출을 하루 단위로 세고(SQLite, 서버를 다시 띄워도 유지), 상한을 넘으면 모델을 부르지 않게 한다.

날짜는 한국 시간 기준이다 (서버는 UTC라 한국 새벽 0~9시에도 날짜가 한국에서 바뀐다). 로컬 모델에는 쓰지 않는다.
LLM_DAILY_CALL_LIMIT: 정하지 않으면 300, 0이면 상한 없음. 질문 하나는 보통 모델 호출 2번이다.
계정 모드에서는 사용자별 상한(USER_DAILY_CALL_LIMIT, 기본 30, 0이면 없음)을 전체 상한과 따로 센다.
웹 검색(돈이 드는 것만)도 하루 단위로 센다: WEB_SEARCH_DAILY_LIMIT(기본 25)와 사용자별 WEB_SEARCH_USER_LIMIT(기본 10). 0이면 없음.
shortcut: 시간대별 한도는 없다 (하루 단위만).
"""
from __future__ import annotations

import contextvars
import datetime as dt
import os
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.environ.get("LLM_USAGE_DB", ROOT / "data" / "llm_usage.sqlite3"))
DEFAULT_LIMIT = 300
DEFAULT_USER_LIMIT = 30
DEFAULT_SUGGEST_LIMIT = 100
DEFAULT_CACHE_LIMIT = 100                                    # 저장된 답을 다시 써도 되는지 묻는 호출 (app/answer_cache.py)
DEFAULT_UNDERSTAND_LIMIT = 500                               # 말뜻을 읽는 호출 (app/understand.py)
UNDERSTAND_USER_LIMIT = 100                                  # 그중 한 사람 몫. 한 사람이 전체를 다 쓰면 모두가 낱말 규칙으로 돌아간다
DEFAULT_SEARCH_LIMIT, DEFAULT_SEARCH_USER_LIMIT = 25, 10      # Tavily 무료 한도는 한 달 1,000번이다
current_user: contextvars.ContextVar = contextvars.ContextVar("usage_user", default=None)      # 요청을 처리하는 동안 누구의 호출인지 (api.py가 정한다)
KST = dt.timezone(dt.timedelta(hours=9))


def today() -> str:
    return dt.datetime.now(KST).date().isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)          # 트랜잭션은 직접 관리한다
    con.execute("create table if not exists usage(day text primary key, calls integer not null)")
    con.execute("create table if not exists usage_user(day text not null, user_id integer not null, calls integer not null, primary key(day, user_id))")
    con.execute("create table if not exists usage_search(day text not null, user_id integer not null, calls integer not null, primary key(day, user_id))")
    return con


def reserve(limit: int, day: str | None = None) -> tuple[bool, int]:
    """호출 한 번을 세어 본다. (허용 여부, 지금까지 센 호출 수). 상한에 닿았으면 세지 않고 (False, 상한)을 돌려준다. 동시에 여러 요청이 와도 상한을 넘지 않는다."""
    day = day or today()
    with closing(_connect()) as con:
        con.execute("begin immediate")                                         # 쓰기 잠금: 확인과 증가가 한 덩어리
        con.execute("insert or ignore into usage(day, calls) values (?, 0)", (day,))
        updated = con.execute("update usage set calls = calls + 1 where day = ? and calls < ?", (day, limit)).rowcount
        calls = con.execute("select calls from usage where day = ?", (day,)).fetchone()[0]
        con.execute("commit")
        return updated == 1, calls


def reserve_user(user_id: int, limit: int, day: str | None = None) -> bool:
    """그 사용자의 하루 호출 한 번을 세어 본다. 상한에 닿았으면 세지 않고 False."""
    day = day or today()
    with closing(_connect()) as con:
        con.execute("begin immediate")
        con.execute("insert or ignore into usage_user(day, user_id, calls) values (?, ?, 0)", (day, user_id))
        ok = con.execute("update usage_user set calls = calls + 1 where day = ? and user_id = ? and calls < ?", (day, user_id, limit)).rowcount == 1
        con.execute("commit")
        return ok


def user_limit() -> int | None:
    raw = (os.environ.get("USER_DAILY_CALL_LIMIT") or "").strip()
    if not raw:
        return DEFAULT_USER_LIMIT
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"USER_DAILY_CALL_LIMIT는 0 이상의 정수여야 합니다 (0 = 상한 없음): {raw!r}")
    return None if n == 0 else n


def _limit(name: str, default: int) -> int | None:
    raw = (os.environ.get(name) or "").strip()
    if raw and not raw.isdecimal():
        raise ValueError(f"{name}는 0 이상의 정수여야 합니다 (0 = 상한 없음): {raw!r}")
    return (int(raw) if raw else default) or None


def reserve_search(day: str | None = None) -> bool:
    """웹 검색 한 번을 전체와 지금 사용자 양쪽에 센다. 어느 한쪽이라도 상한에 닿았으면 아무것도 세지 않고 False."""
    day, uid = day or today(), current_user.get()
    limits = {0: _limit("WEB_SEARCH_DAILY_LIMIT", DEFAULT_SEARCH_LIMIT)}      # 0번은 전체 (사용자 번호는 1부터)
    if uid is not None:
        limits[uid] = _limit("WEB_SEARCH_USER_LIMIT", DEFAULT_SEARCH_USER_LIMIT)
    with closing(_connect()) as con:
        con.execute("begin immediate")
        counts = dict(con.execute("select user_id, calls from usage_search where day = ?", (day,)).fetchall())
        ok = all(limit is None or counts.get(who, 0) < limit for who, limit in limits.items())
        if ok:
            con.executemany("insert into usage_search(day, user_id, calls) values (?, ?, 1) on conflict(day, user_id) do update set calls = calls + 1", [(day, who) for who in limits])
        con.execute("commit")
        return ok


def reserve_suggest(day: str | None = None) -> bool:
    """추천 질문을 만드는 호출 한 번을 답변 호출과 따로 센다. SUGGEST_DAILY_LIMIT: 비우면 100, 0이면 AI로 만들지 않는다."""
    raw = (os.environ.get("SUGGEST_DAILY_LIMIT") or "").strip()
    if raw and not raw.isdecimal():
        raise ValueError(f"SUGGEST_DAILY_LIMIT는 0 이상의 정수여야 합니다: {raw!r}")
    return reserve(int(raw) if raw else DEFAULT_SUGGEST_LIMIT, "suggest " + (day or today()))[0]      # 같은 표에 이름을 붙여 둔다


def reserve_understand(day: str | None = None) -> bool:
    """말뜻을 읽는 호출 한 번을 답변 호출과 따로 센다. UNDERSTAND_DAILY_LIMIT: 비우면 500, 0이면 쓰지 않는다 (낱말 규칙으로 답한다)."""
    raw = (os.environ.get("UNDERSTAND_DAILY_LIMIT") or "").strip()
    if raw and not raw.isdecimal():
        raise ValueError(f"UNDERSTAND_DAILY_LIMIT는 0 이상의 정수여야 합니다: {raw!r}")
    key, uid = "understand " + (day or today()), current_user.get()
    if uid is not None and not reserve(UNDERSTAND_USER_LIMIT, f"{key} u{uid}")[0]:
        return False
    return reserve(int(raw) if raw else DEFAULT_UNDERSTAND_LIMIT, key)[0]


def used(day: str | None = None) -> int:
    if not DB_PATH.exists():
        return 0
    with closing(_connect()) as con:
        row = con.execute("select calls from usage where day = ?", (day or today(),)).fetchone()
        return row[0] if row else 0


def daily_limit() -> int | None:
    """None이면 상한 없음. 잘못된 값은 조용히 무제한이 되지 않게 오류로 알린다."""
    raw = (os.environ.get("LLM_DAILY_CALL_LIMIT") or "").strip()
    if not raw:
        return DEFAULT_LIMIT
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise ValueError(f"LLM_DAILY_CALL_LIMIT는 0 이상의 정수여야 합니다 (0 = 상한 없음): {raw!r}")
    return None if n == 0 else n
