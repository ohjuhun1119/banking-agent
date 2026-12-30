"""하나은행이 아닌 은행의 정기예금 중도해지 이자 계산 (세전). 모델을 거치지 않고 코드가 계산한다.

표는 은행 공식 자료를 읽고 옮긴 것이다 (2026-12-28 확인, 2026-12-29 다시 대조). 중도해지 이율은 가입한 날의 표를 따르는데 공개된 것은 대부분 지금 표라,
지금 표로 계산하고 그 사실을 답에 밝힌다 (사용자 결정 2026-12-29). 사용자가 은행 앱의 중도해지 이율을 알려 주면 표 대신 그 이율로 계산한다.
shortcut: 은행마다 대표 상품의 표 하나만 있다. 표가 다른 상품이 확인되면 상품 이름으로 가른다
shortcut: 원문이 바뀌면 scripts/check_bank_pages.py가 이슈로 알리지만 표는 사람이 고친다. 토스뱅크 원문은 글을 읽을 수 없어 한 달에 한 번 직접 비교한다
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction

from app.tools.dates import add_months, completed_months
from app.tools.interest import DAY_COUNT, interest_won, near_holiday_maturity, truncate_rate


@dataclass(frozen=True)
class Table:
    product: str
    as_of: str
    url: str
    tiers: tuple                 # (경과 상한, 기본금리에 곱하는 % 또는 None(고정), 최저 또는 고정 이율). 상한의 단위는 unit
    unit: str = "month"          # month: N개월 미만 / month_to: N개월 이하 / day: N일 미만
    ratio: str = "day"           # 경과율: day 경과일수/계약일수, month 경과월수/계약월수 (월 미만 버림)
    rounds_rate: bool = False    # 이율 끝수(셋째 자리까지)가 원문에 적혀 있나
    since: date | None = None    # 이 날부터 가입한 예금에 쓰는 표 (원문에 적힌 경우만)
    until: date | None = None


_WOORI = "https://spot.wooribank.com/pot/Dream?withyou=PODEP0049"
_WOORI_LONG = ((6, 50), (9, 70), (11, 80), (None, 90))
TABLES = {
    "카카오뱅크": (Table("카카오뱅크 정기예금", "2026년 12월 29일 확인", "https://www.kakaobank.com/products/deposit",
                      ((1, 10, "0.10"), (3, 30, "0.30"), (6, 50, "0.50"), (9, 70, "0.50"), (11, 80, "0.50"), (None, 90, "0.50"))),),
    "우리은행": (Table("우리은행 정기예금", "2026년 12월 29일 확인", _WOORI, ((3, None, "0.10"), *((m, p, "0.15") for m, p in _WOORI_LONG)), since=date(2020, 6, 17)),
             Table("우리은행 정기예금", "2018년 10월 30일부터 2020년 6월 16일까지 가입분", _WOORI,
                   ((1, None, "0.10"), (3, None, "0.30"), *((m, p, "0.50") for m, p in _WOORI_LONG)), since=date(2018, 10, 30), until=date(2020, 6, 16))),
    "NH농협은행": (Table("NH올원e예금", "2025년 8월 5일 심의", "https://img.nonghyup.com/file/ebank/product/guide/10001160_pi.pdf",
                     ((3, None, "0.10"), (6, 50, "0.10"), (9, 60, "0.10"), (11, 70, "0.10"), (None, 80, "0.10")), ratio="month", rounds_rate=True),),
    "신한은행": (Table("신한 슈퍼SOL 웰컴 정기예금", "2026년 10월 2일 기준", "https://img.shinhan.com/sbank2016/seol/20260921000001830001LC000030.PDF",
                   ((1, None, "0.10"), (3, 20, "0.10"), (6, 30, "0.10"), (9, 70, "0.10"), (11, 80, "0.10"), (None, 90, "0.10")), ratio="month"),),
    "케이뱅크": (Table("코드K 정기예금", "2026년 12월 29일 확인", "https://www.kbanknow.com/web/product/deposit/codek-fixed",
                   ((30, None, "0.10"), (90, None, "0.30"), (180, None, "0.50"), (270, 70, "0.50"), (330, 80, "0.50"), (None, 90, "0.50")), unit="day"),),
    "토스뱅크": (Table("토스뱅크 원하는 날 만기되는 정기예금", "2026년 12월 29일 확인", "https://www.tossbank.com/product-service/savings/dday-deposit",
                   ((1, None, "0.10"), (3, None, "0.30"), (6, 50, "0.30"), (9, 70, "0.40"), (11, 80, "0.50"), (None, 90, "0.50")), unit="month_to"),),
}
NEEDED = ("principal", "start_date", "maturity_date", "termination_date")
MAX_RATE = 20


def table_for(bank: str, start: date | None) -> Table | None:
    """가입일에 맞는 표. 가입일 범위가 적힌 표가 있는데 어디에도 들지 않으면 None (그때의 표를 모른다)."""
    tables = TABLES.get(bank, ())
    if start is None:
        return tables[0] if tables else None
    return next((t for t in tables if (t.since is None or t.since <= start) and (t.until is None or start <= t.until)), None)


def _label(table: Table, i: int) -> str:
    unit, over, under = ("일", "이상", "미만") if table.unit == "day" else ("개월", "초과", "이하") if table.unit == "month_to" else ("개월", "이상", "미만")
    low, high = table.tiers[i - 1][0] if i else None, table.tiers[i][0]
    return " ~ ".join(x for x in (f"{low}{unit} {over}" if low else "", f"{high}{unit} {under}" if high else "") if x)


def _tier(table: Table, start: date, end: date) -> int:
    def within(limit):
        if limit is None:
            return True
        if table.unit == "day":
            return (end - start).days < limit
        return end <= add_months(start, limit) if table.unit == "month_to" else end < add_months(start, limit)
    return next(i for i, (limit, _, _) in enumerate(table.tiers) if within(limit))


def describe(bank: str) -> str:
    """지금 표를 글로."""
    t = table_for(bank, None)
    ratio = "경과월수/계약월수" if t.ratio == "month" else "경과일수/계약일수"
    rows = [f"- {_label(t, i)}: " + (f"연 {low}%" if pct is None else f"기본금리 × {pct}% × {ratio} (최저 연 {low}%)") for i, (_, pct, low) in enumerate(t.tiers)]
    return "\n".join(rows)


def calc(bank: str, principal: int, start_date: date, maturity_date: date, termination_date: date, base_rate=None, own_rate=None) -> dict:
    """status: ok · need_base_rate(기본금리를 물어야 함) · need_own_rate(표가 없어 은행 앱의 중도해지 이율을 물어야 함) · invalid_input · not_early_termination"""
    start, maturity, end = start_date, maturity_date, termination_date
    if maturity <= start:
        return {"status": "invalid_input", "field": "maturity_date", "message": "만기일이 가입일보다 뒤여야 해요. 만기일을 다시 알려 주세요."}
    if end < start:
        return {"status": "invalid_input", "field": "termination_date", "message": "해지일이 가입일보다 앞서 있어요. 해지일을 다시 알려 주세요."}
    for name, rate in (("base_rate", base_rate), ("own_rate", own_rate)):
        if rate is not None and not 0 < Decimal(str(rate)) <= MAX_RATE:
            return {"status": "invalid_input", "field": name, "message": f"금리는 0% 초과 {MAX_RATE}% 이하여야 해요. 다시 알려 주세요."}
    if end >= maturity:
        return {"status": "not_early_termination", "message": "해지일이 만기일이거나 그 뒤라 중도해지가 아니에요. 만기 이자는 은행 앱에서 확인해 주세요."}
    days, term = (end - start).days, (maturity - start).days
    table, assumptions = table_for(bank, start), []
    if own_rate is not None:
        rate, section = Decimal(str(own_rate)), "알려 주신 중도해지 이율"
        steps = [f"중도해지 이율: 알려 주신 연 {rate}%"]
        table = None
    elif table is None:
        return {"status": "need_own_rate"}
    else:
        i = _tier(table, start, end)
        _, pct, low = table.tiers[i]
        section, low = _label(table, i), Decimal(low)
        if pct is None:
            rate, steps = low, [f"{section}: 연 {low}% (고정)"]
        elif base_rate is None:
            return {"status": "need_base_rate", "section": section}
        else:
            done, whole, unit = (completed_months(start, end), completed_months(start, maturity), "개월") if table.ratio == "month" else (days, term, "일")
            if not whole:                              # 계약이 한 달이 안 되면 월수 비율을 낼 수 없다
                return {"status": "need_own_rate"}
            cut = truncate_rate(Fraction(Decimal(str(base_rate))) * Fraction(pct, 100) * Fraction(done, whole))
            rate = max(cut, low)
            steps = [f"{section}: 기본금리 {base_rate}% × {pct}% × {done}{unit}/{whole}{unit} = 연 {cut}%" + (f" → 최저 연 {low}% 적용" if cut < low else "")]
            assumptions.append("알려 주신 기본금리를 가입일 당시 고시된 기본금리로 보았습니다 (우대금리는 빼야 합니다)")
            if not table.rounds_rate:
                assumptions.append("이율은 소수점 셋째 자리까지 쓰고 넷째 자리부터 버렸습니다 (은행 자료에 끝수 규칙이 없음)")
        assumptions.append(f"{table.product}의 중도해지 이율표({table.as_of})로 계산했습니다" + ("" if table.since else ". 가입한 날의 표가 다르면 금액이 달라집니다"))
    interest = interest_won(principal, rate, days)
    assumptions.append(f"이자는 {DAY_COUNT}일로 나누고 원 미만을 버렸습니다. 세금을 떼기 전 금액입니다")
    steps.append(f"이자 = 원금 {principal:,}원 × {rate}% × {days}일 / {DAY_COUNT}일 = {interest:,}원")
    warnings = ["만기일이 휴일이고 해지일이 직전 영업일이라, 중도해지가 아니라 만기 해지로 처리될 수 있습니다. 은행에 확인해 주세요"] if near_holiday_maturity(maturity, end) else []
    return {"status": "ok", "bank": bank, "interest_krw": interest, "payout_krw": principal + interest, "rate_pct": str(rate), "section": section, "product": table.product if table else None,
            "url": table.url if table else None, "formula": steps, "assumptions": assumptions, "warnings": warnings,
            "summary": f"{bank}, {start} 가입, {end} 해지: 경과 {days}일, {section}, 연 {rate}% → 세전 이자 {interest:,}원"}
