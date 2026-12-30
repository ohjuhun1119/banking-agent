"""하나은행이 아닌 은행 예금의 중도해지 이자를 대화로 계산한다. 모델을 거치지 않는다 (계산은 app/tools/bank_interest.py).

은행을 정하는 일은 bank_rates.plan이 한다. 여기서는 말한 값을 읽어 모자란 것을 되묻고, 다 모이면 계산해 표의 출처와 가정을 함께 답한다.
표를 확인하지 못한 은행은 사용자가 은행 앱에서 본 중도해지 이율을 알려 줄 때만 계산한다.
"""
from __future__ import annotations

import re
from datetime import date

from app.evidence import calc_card
from app.grounding import extract_facts
from app.korean_numbers import normalize_numerals
from app.relative_dates import date_mentions
from app.slots import message_slots
from app.tools import bank_interest as bi
from app.tools.bank_pages import guide
from app.tools.dates import add_months

NAMES = {"principal": "원금", "start_date": "가입일", "maturity_date": "만기일", "termination_date": "해지할 날", "base_rate": "기본금리", "own_rate": "은행 앱에 나온 중도해지 이율"}
DATES = ("start_date", "maturity_date", "termination_date")
_PERCENT = r"(\d+(?:\.\d+)?)\s*(?:%|퍼센트|프로)"
_OWN = re.compile(r"중도\s?해지\s?(?:이율|이자율|금리)(?:(?!기본|우대|약정|최고)[^\d%.?!]){0,12}" + _PERCENT)
_BASE = re.compile(r"기본\s?(?:금리|이율|이자율)[^\d%.?!]{0,10}" + _PERCENT)
_BARE_RATE = re.compile(r"^\D{0,12}(\d{1,2}(?:\.\d+)?)\s*(?:%|퍼센트|프로)?\D{0,12}$")
_NOT_THE_RATE = re.compile(r"\d\s?(?:년|개월|달|일|월|만|원)|(?:우대|약정|최고)(?![^.?!]{0,8}(?:빼|제외|말고|없))")      # 되물은 금리가 아닌 숫자
_SO_FAR = re.compile(r"\d+\s?(?:년|개월|달)\s?(?:정도|쯤|이|은|을|를)?\s?(?:남|지났|지나|지난|됐|되었|된|째)")                  # 계약 기간이 아니라 지난 · 남은 기간
_INTEREST = re.compile(r"(?:이자|손해|손실|세금)[가-힣\s]{0,2}\d[\d,.]*\s?[십백천만억]*\s?원?")                        # 원금이 아닌 금액
_ELSE = re.compile(r"적금|대출|담보|카드|세금|보호|상담|재예치|추천|어디|제일|가장|취소")
_BARE_TERM = re.compile(r"^\D{0,6}(\d{1,2})\s*(년|개월|달)\D{0,8}$")
_UNSURE = re.compile(r"모르|몰라|모름|기억[^.?!]{0,4}안|못\s?찾|안\s?(?:나와|보여)")
_TEN_THOUSAND = re.compile(r"(?<!\d)1\s?만|10,?000|만\s?원")   # '만기' · '만 1년'의 '만'은 1만 원이 아니다
MIN_AMOUNT = 10_000                                    # '3개월' 같은 숫자를 원금으로 읽지 않게
MARK = "중도해지 이자"                                  # 되물음과 결과에 모두 들어 있다: 다음 말이 여기에 이어지는지 볼 때 쓴다


def read_values(text: str, known: dict, waiting: list[str], today: date) -> dict:
    """이번 말에서 새로 읽은 값. waiting: 방금 되물은 칸. 하나만 물었으면 '3.1%' · '2027-01-05'처럼 이름 없이 답해도 그 칸으로 읽는다."""
    text = _INTEREST.sub(" ", _SO_FAR.sub(" ", normalize_numerals(text)))
    t, got = text, message_slots(text, today)
    facts = extract_facts(text, today)
    amounts = {a for a in facts.amounts if a > MIN_AMOUNT or (a == MIN_AMOUNT and _TEN_THOUSAND.search(t))}
    if len(amounts) == 1:
        got["principal"] = amounts.pop()
    got.pop("base_rate", None)
    own, base = _OWN.findall(t), _BASE.findall(t)
    if len(set(own)) == 1:
        got["own_rate"] = float(own[0])
    if len(set(base)) == 1:
        got["base_rate"] = float(base[0])
    rates, bare = [f for f in waiting if f.endswith("rate")], _BARE_RATE.search(t)
    if len(rates) == 1 and not (own or base) and not amounts and not date_mentions(t, today) and not _NOT_THE_RATE.search(t) and not _UNSURE.search(t):
        percent = re.findall(_PERCENT, t)
        if len(set(percent)) == 1 or (waiting == rates and bare):
            got[rates[0]] = float(percent[0] if percent else bare.group(1))
    asked = [f for f in waiting if f in DATES]
    if len(asked) == 1 and not any(f in got for f in DATES):
        days = {m.date for m in date_mentions(t, today)}
        if len(days) == 1:
            got[asked[0]] = days.pop()
    start = got.get("start_date") or known.get("start_date")
    if "maturity_date" not in got and start and (not known.get("maturity_date") or facts.terms):
        term = _BARE_TERM.search(t) if asked == ["maturity_date"] else None
        terms = set(facts.terms) or ({(int(term.group(1)), "year" if term.group(2) == "년" else "month")} if term else set())
        if len(terms) == 1:
            n, unit = terms.pop()
            got["maturity_date"] = add_months(start, n * 12 if unit == "year" else n)
    return got


def _load(values: dict) -> dict:
    return {k: date.fromisoformat(v) if k in DATES else v for k, v in values.items()}


def _keep(values: dict) -> dict:
    return {k: v.isoformat() if isinstance(v, date) else v for k, v in values.items()}


def continues(text: str, last_reply: str, memory: dict | None, today: date) -> bool:
    """앞의 계산에 이어지는 말인가: 되물은 값에 답했거나, 결과를 본 뒤 값만 바꿔 다시 물었다."""
    calc = (memory or {}).get("calc")
    if not calc or MARK not in last_reply or _ELSE.search(text):
        return False
    if re.search(r"(?:금리|이율)[^%]*(?:알려|얼마|몇|비교|어때)", text) and not re.search(r"\d\s?(?:%|퍼센트|프로)", text):
        return False                                   # 새로 금리를 묻는 말
    if not calc["waiting"] and re.search(r"만기\s?(?:때|에|까지)?\s?(?:이자|해지)", text):
        return False                                   # 만기 이자를 새로 묻는 말
    if any(f.endswith("rate") for f in calc["waiting"]) and _UNSURE.search(text):
        return True
    if calc["waiting"] and (_SO_FAR.search(text) or re.search(r"(?:우대|약정|최고)[^.?!]{0,8}\d", text)):
        return True                                    # 값으로 쓸 수 없는 답: 다시 묻는다
    new = read_values(text, _load(calc["values"]), calc["waiting"], today)
    return bool(new) and (bool(calc["waiting"]) or bool({"own_rate", "base_rate"} & new.keys()) or bool(re.search(r"이자|얼마|해지|해약|깨|계산|이면|라면", text)))


def _need(bank: str, missing: list[str]) -> str:
    names = [NAMES[f] for f in missing]
    text = f"{bank} 예금의 {MARK}를 계산하려면 {', '.join(names)}{'이' if (ord(names[-1][-1]) - 0xAC00) % 28 else '가'} 필요해요. 알려 주세요."
    if any(f in missing for f in bi.NEEDED) and len(missing) > 1:
        text += "\n예: 1000만원, 2026년 3월 2일 가입, 2027년 3월 2일 만기, 오늘 해지"
    if "own_rate" in missing:
        text += f"\n{bank}은 맞는 이율표를 확인하지 못해서, 은행 앱이나 홈페이지에 나온 중도해지 이율(연 %)이 있어야 계산할 수 있어요." + _link(bank)
    return text


def _link(bank: str) -> str:
    url = guide(bank, "정기예금 중도해지 이율")
    return f"\n{bank} 공식 페이지: {url}" if url else ""


def start(bank: str) -> dict:
    """이율표를 보여 준 뒤 값을 말하면 이어서 계산하게 하는 기억."""
    return {"bank": bank, "values": {}, "waiting": list(bi.NEEDED)}


def reply(bank: str, texts: list[str], memory: dict | None, today: date) -> dict:
    """{"answer", "status", "calc": 다음 말에서 이어 쓸 값, "evidence"}. memory: 같은 은행을 계산하던 중이면 그 값."""
    old = memory if memory and memory.get("bank") == bank else {}
    values, waiting = _load(old.get("values") or {}), list(old.get("waiting") or [])
    unsure = bool(waiting) and bool(_UNSURE.search(texts[-1]))
    for text in texts:
        new = read_values(text, values, waiting, today)
        if "own_rate" not in new and ("base_rate" in new or any(f in new and new[f] != values.get(f) for f in DATES)):
            values.pop("own_rate", None)               # 알려 준 이율은 그 날짜에 해지할 때의 것이다. 기본금리를 새로 말하면 표로 계산한다
        values.update(new)

    def ask(missing, text=None, status="missing_info"):
        return {"answer": text or _need(bank, missing), "status": status, "calc": {"bank": bank, "values": _keep(values), "waiting": missing}, "evidence": []}
    missing = [f for f in bi.NEEDED if f not in values]
    needs_own = "own_rate" not in values and bi.table_for(bank, values.get("start_date")) is None
    if missing or needs_own:
        return ask(missing + (["own_rate"] if needs_own else []))
    result = bi.calc(bank, **values)
    if result["status"] == "need_own_rate":
        return ask(["own_rate"])
    if result["status"] == "need_base_rate":
        head = "가입할 때 받은 상품 안내나 은행 앱의 예금 상세 화면에서 확인할 수 있어요. " if unsure else ""
        return ask(["base_rate"], f"{head}{bank} 예금의 {MARK}를 계산하려면 가입일 당시 기본금리가 필요해요 ({result['section']} 구간). 우대금리를 뺀 기본금리는 연 몇 %였나요?\n"
                   "은행 앱에 중도해지 이율이 나와 있으면 '중도해지 이율 1.2%'처럼 알려 주셔도 돼요.", "need_base_rate")
    if result["status"] == "invalid_input":
        values.pop(result["field"])
        return ask([result["field"]], f"{bank} 예금의 {MARK}를 계산하지 못했어요. {result['message']}", "invalid_input")
    done = {"bank": bank, "values": _keep(values), "waiting": []}
    if result["status"] != "ok":
        return {"answer": f"{bank} 예금: {result['message']} 여기서는 {MARK}만 계산해요.", "status": result["status"], "calc": done, "evidence": []}
    lines = [f"{bank} 예금을 {values['termination_date']}에 해지하면 세전 {MARK}는 **약 {result['interest_krw']:,}원**이에요. 원금과 합치면 약 {result['payout_krw']:,}원이에요.",
             *(f"- {step}" for step in result["formula"])]
    table = bi.table_for(bank, values["start_date"]) if result["url"] else None
    if table:
        when = "가입한 날에 맞는 표로 계산했어요." if table.since else "지금 표로 계산했어요. 중도해지 이율은 가입한 날의 표를 따르므로 그때의 표가 다르면 금액이 달라져요."
        lines.append(f"\n{table.product}의 {when} 다른 상품이면 표가 다를 수 있어요. 은행 앱에 나온 중도해지 이율을 알려 주시면 그 이율로 다시 계산해 드릴게요.\n출처: {table.product} 중도해지 이율표({table.as_of}) {table.url}")
    else:
        lines.append("\n알려 주신 이율로 계산했어요. 끝수 처리에 따라 실제와 조금 다를 수 있어요.")
    lines += [f"주의: {w}." for w in result["warnings"]]
    return {"answer": "\n".join(lines), "status": "ok", "calc": done, "evidence": [calc_card(result)]}


def describe(bank: str) -> str:
    """이율표만 묻는 질문의 답."""
    table = bi.table_for(bank, None)
    if table is None:
        return f"{bank}은 중도해지 이율표를 확인하지 못했어요." + _link(bank) + f"\n은행 앱에 나온 중도해지 이율과 원금, 날짜를 알려 주시면 {MARK}는 계산해 드릴 수 있어요."
    return (f"**{table.product} 중도해지 이율** ({table.as_of})\n{bi.describe(bank)}\n\n중도해지 이율은 가입한 날의 표를 따르고, 다른 상품이면 다를 수 있어요. "
            f"원금, 가입일, 만기일, 해지할 날을 알려 주시면 {MARK}를 계산해 드릴게요.\n출처: {table.url}")
