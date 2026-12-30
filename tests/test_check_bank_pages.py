"""은행 페이지 변경 확인(scripts/check_bank_pages.py). 인터넷에 접속하지 않는다."""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_bank_pages as c  # noqa: E402

DAY = date(2026, 12, 30)
OLD = "메뉴 안내 중도해지이율 1개월 미만 0.1% 3개월 미만 0.3%"


def found(text, until=None, table=False):
    old = {"u": {**c.fingerprint(OLD), "until": None}}
    now = {"u": None if text is None else {**c.fingerprint(text), "until": until}}
    return "\n".join(c.problems(now, old, {"u": ("가은행", "나예금", table)}, DAY))


def test_only_real_changes_are_told():
    assert found(OLD) == "" == found("새 배너가 붙은 메뉴 " + OLD) == found(OLD.replace("0.3", "0.2"))      # 금리만 바뀐 것은 계산표일 때만
    assert "계산표" in found(OLD.replace("0.3", "0.2"), table=True)
    assert "글이 바뀌었어요" in found(OLD.replace("미만", "이하")) and "글이 없어졌어요" in found("메뉴")
    assert "열리지 않아요" in found(None)


def test_the_end_of_the_valid_period():
    assert "끝나요" in found(OLD, "2027-01-10") and "끝났어요" in found(OLD, "2026-12-29") and found(OLD, "2027-06-30") == ""


def test_every_table_is_watched():
    assert {t.url for ts in c.bank_interest.TABLES.values() for t in ts} == {u for u, x in c.targets().items() if x[2]}
