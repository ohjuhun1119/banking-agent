"""사용자가 질문에 적은 값을 읽어, 모델이 계산 도구에 빠뜨린 칸을 채운다.

왜 필요한가: 5일차 측정(missing_arg)과 검증용 20문항 실제 모델 결과에서, 모델은 질문에 적힌 만기일을 계산 도구에 넣지 않았다
(값이 충분했던 3문항 모두 만기일을 또 물었고 계산 단계까지 가지 못했다). 문구를 바꿔도 줄지 않아서 코드로 채운다.
값 근거 대조(grounding)가 '말하지 않은 값을 빼는' 쪽이라면, 이것은 '말한 값을 빠뜨린 칸을 채우는' 쪽이다.

규칙 (틀린 값을 채우느니 비워 둔다: 확실한 것만)
  날짜   역할이 분명한 날짜만: 날짜 바로 앞의 라벨('만기는 내년 4월 2일')이나 바로 뒤의 키워드('2025년 6월 1일에 들었고', '오늘 해지하면').
         같은 역할로 읽힌 날짜가 둘 이상이면 채우지 않는다. 신규일이 오늘보다 뒤인 경우도 채우지 않는다.
  만기일  말한 신규일에 'N년 만기' · 'N개월짜리'를 더한 날 (역할이 분명한 만기일이 없을 때)
  원금   100만 원 이상 금액이 한 문장에 정확히 하나일 때만 (금액이 둘이면 어느 것이 원금인지 모른다)
  기본금리  '기본금리는 3.5%'처럼 기본금리라고 말한 것만 (그냥 '금리 연 3%'는 적용금리일 수 있어 채우지 않는다)
모델이 이미 넣은 값은 덮어쓰지 않는다. 문장(메시지)마다 따로 읽고, 나중 문장이 앞 문장을 덮어쓴다.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

from app.grounding import _TERM_PATTERNS, extract_facts
from app.korean_numbers import normalize_numerals
from app.relative_dates import ROLE_FIELD, date_mentions, mask_mentions
from app.tools.dates import add_months

_BASE_RATE = re.compile(r"기본\s?금리\s*(?:는|가|은|이|:)?\s*(?:연\s*)?(\d+(?:\.\d+)?)\s*(?:%|퍼센트|프로)")
_TERM_THEN_DAY = re.compile(r"((?:년|개월|달)\s?만기)\s+(?=(?:오늘|지금|당장|내일|모레)\s*(?:바로\s*)?(?:해지|해약|깨))")   # '1년 만기 지금 해지': 지금은 만기일이 아니라 해지일이다
MIN_PRINCIPAL = 1_000_000


def message_slots(text: str, today: date) -> dict:
    """한 문장에서 확실하게 읽을 수 있는 값 {칸: 값}."""
    text = _TERM_THEN_DAY.sub(r"\1, ", text or "")
    t = normalize_numerals(text)
    mentions = date_mentions(t, today)
    slots: dict = {}
    for role, fld in ROLE_FIELD.items():
        cands = {m.date for m in mentions if m.role == role}
        if len(cands) == 1:
            slots[fld] = cands.pop()
    if "start_date" in slots and slots["start_date"] > today:        # 아직 오지 않은 날을 가입일이라고 읽지 않는다
        del slots["start_date"]
    facts = extract_facts(text, today)
    big = {a for a in facts.amounts if a >= MIN_PRINCIPAL}
    if len(big) == 1:
        slots["principal"] = big.pop()
    rates = {Decimal(x) for x in _BASE_RATE.findall(t)}
    if len(rates) == 1:
        slots["base_rate"] = float(rates.pop())
    terms = set(facts.terms)
    if "maturity_date" not in slots and "start_date" in slots and len(terms) == 1:
        n, unit = next(iter(terms))
        slots["maturity_date"] = add_months(slots["start_date"], n * 12 if unit == "year" else n)
    return slots


def slots_from_texts(texts: list[str], today: date) -> dict:
    """대화의 사용자 말 전체에서 읽은 값. 나중 문장이 앞 문장을 덮어쓴다."""
    merged: dict = {}
    for t in texts:
        if isinstance(t, str):
            merged.update(message_slots(t, today))
    return merged


_SHARED = re.compile(r"둘\s?다|셋\s?다|모두|전부|똑같|동일|같은|각각|공통")
_SENTENCE = re.compile(r"(?<=[.?!？])\s+|\n+")
# 가입일이 같아도 예금이 둘이라는 말. '3000만원 중 1000만원만' · '3000만원이면요?'는 한 예금의 이야기다
_SEVERAL = re.compile(r"(?:두|세|2|3)\s?(?:개|건|계좌|예금)|둘\s?(?:다|로)|셋\s?다|하나는|하나\s?더|(?:첫|두|세)\s?번?\s?째|각각|따로|나머지|다른\s?(?:하나|예금|계좌|건)|만\s?원(?:짜리)?(?:이?랑|하고|과)\s")
_ANOTHER = re.compile(r"하나\s?더|또\s|같은\s?날|다른\s?(?:예금|계좌|건)|(?:두|세)\s?번째|만\s?원(?:짜리)?도")
OWN_FIELDS = ("principal", "maturity_date", "base_rate")          # 예금마다 다른 값 (해지일은 '둘 다 오늘'처럼 함께 말하는 일이 많다)


def _tokens(text: str, today: date, known_start: date | None = None) -> list[tuple[int, str, object]]:
    """글에 나온 순서대로 (위치, 칸, 값). 기본금리는 모델이 넣을 수 있는 금리 숫자를 모두 본다."""
    mentions = date_mentions(text, today)
    # '4월 20일에 2000만원 넣은 건요?': 낱말이 멀어 역할을 못 읽은 날짜도 바로 뒤에 금액이 오면 가입일로 본다
    out = [(m.start, ROLE_FIELD[m.role or "start"], m.date) for m in mentions
           if m.role in ("start", "maturity") or m.role is None and m.kind != "monthday" and re.match(r"에\s?(?:[가-힣]{1,4}\s)?\d|에[^.?!\n]{0,20}(?:넣|가입|들었|만들)", text[m.end:])]
    rest = mask_mentions(text, mentions)
    starts = [(pos, v) for pos, f, v in out if f == "start_date"]
    for m in (m for p in _TERM_PATTERNS for m in p.finditer(rest)):      # '1년 만기'는 가장 가까운 앞의 가입일(없으면 첫 가입일)에 더한 만기일이다
        start = next((v for pos, v in reversed(starts) if pos < m.start()), starts[0][1] if starts else known_start)
        if start:
            out.append((m.start(), "maturity_date", add_months(start, int(m[1]) * (12 if m[2] == "년" else 1))))
    for m in re.finditer(r"[\d][\d,.]*\s?(?:[십백천만억]\s?[\d,]*\s?)*원?", rest):
        big = {a for a in extract_facts(m[0], today).amounts if a >= MIN_PRINCIPAL}
        if len(big) == 1:
            out.append((m.start(), "principal", big.pop()))
    out += [(m.start(1), "base_rate", float(m[1])) for m in re.finditer(r"(?<![\d.,])(\d+(?:\.\d+)?)\s*(?:%|퍼센트|프로)", rest)]
    return sorted(out, key=lambda x: x[0])


def deposit_values(texts: list[str], today: date) -> list[dict]:
    """예금을 둘 이상 말했으면 예금마다 {칸: 값들}. 하나뿐이면 빈 목록. 가입일이 다르거나, 둘이라고 말하면서 원금이나 만기일이 다르면 다른 예금이다.

    같은 칸이 다시 나오면 다음 예금으로 본다. 함께 말한 금리('둘 다 3.2%', '기본금리는 3.2%예요.' 한 문장, 나중 메시지의 답)는 'shared'에 둔다.
    나중 메시지의 가입일은 원금이나 만기일도 함께 말했을 때만 다른 예금이다 ('가입일은 1월 12일이에요'는 고쳐 말한 것이다).
    shortcut: 가입일 · 원금 · 만기일이 모두 같은 두 예금은 구별하지 못한다. 그런 질문이 나오면 말한 순서로 나눈다
    """
    groups: list[dict] = []
    for text in (normalize_numerals(t) for t in texts if isinstance(t, str)):
        tokens = _tokens(text, today, next(iter(groups[-1].get("start_date") or ()), None) if groups else None)      # '같은 날 2000만원도 1년 만기로 넣었는데'
        fields = {f for _, f, _ in tokens}
        another = "principal" in fields and _ANOTHER.search(text)
        if groups and not another and not ("start_date" in fields and len(fields - {"base_rate"}) > 1):
            for _, f, v in tokens:
                if f == "base_rate":
                    groups[-1].setdefault("shared", []).append(v)
                elif f == "start_date":
                    groups[-1].setdefault(f, set()).add(v)
            continue
        cuts = [0, *(m.end() for m in _SENTENCE.finditer(text)), len(text) + 1]
        found: list[dict] = [{}]
        shared = []
        for pos, f, v in tokens:
            if f == "base_rate":
                lo = max(c for c in cuts if c <= pos)
                hi = min(c for c in cuts if c > pos)
                alone = not any(lo <= p < hi and g != "base_rate" for p, g, _ in tokens)
                if alone or _SHARED.search(text[max(lo, pos - 14):min(hi, pos + 14)]):
                    shared.append(v)
                    continue
            if found[-1].get(f) == {v} and f != "principal":     # '1년 만기(2027년 1월 10일)'처럼 같은 값을 두 번 말했다
                continue
            if f in found[-1]:
                found.append({})
            found[-1][f] = {v}
        kept: list[dict] = []
        several = bool(_SEVERAL.search(text))
        first_start = next((g["start_date"] for g in found if "start_date" in g), groups[-1].get("start_date") if groups else None)
        for g in found:
            last = kept[-1] if kept else {}
            differs = several and any(f in g and f in last and g[f] != last[f] for f in ("principal", "maturity_date"))
            if "start_date" in g or not kept or differs:
                if "principal" in last and "principal" not in g and ("start_date" not in g or re.search(r"원\s?씩", text)):
                    g = {**g, "principal": set(last["principal"])}      # '1000만원씩 두 개'
                kept.append(g if "start_date" in g or not first_start else {**g, "start_date": set(last.get("start_date") or first_start)})
            else:                                            # 가입일이 없고 다른 예금이라는 말도 없는 조각은 앞 예금의 이야기다
                for f, v in g.items():
                    last.setdefault(f, set()).update(v)
        if shared:
            kept[-1]["shared"] = shared
        groups += kept
    keys = {tuple(frozenset(g.get(f, ())) for f in ("start_date", "principal", "maturity_date")) for g in groups if g.get("start_date")}
    return groups if len(keys) > 1 else []


def own_values_only(args: dict, texts: list[str], today: date) -> tuple[dict, dict, set]:
    """다른 예금에 대해 말한 값을 이 예금의 계산에서 뺀다. 반환: (남은 인자, 뺀 값, 이 예금에 말하지 않아 채우면 안 되는 칸)"""
    groups = deposit_values(texts, today)
    try:
        start = date.fromisoformat(str(args.get("start_date")))
    except ValueError:
        return args, {}, set()
    mine = [g for g in groups if start in g.get("start_date", ())]
    if not mine:
        return args, {}, set()
    for f in OWN_FIELDS:      # 가입일이 같은 예금은 원금, 만기일, 금리 순으로 고른다
        same = [g for g in mine if not g.get(f) or str(args.get(f)) in {str(v) for v in g.get(f, ())}]
        mine = same if len(mine) > 1 and same else mine
    args, dropped, unsaid = dict(args), {}, set()
    shared = [v for g in groups for v in g.get("shared", ())]
    for f in OWN_FIELDS:
        own = {v for g in mine for v in g.get(f, ())} or (set(shared[-1:]) if f == "base_rate" else set())
        others = {v for g in groups for v in g.get(f, ())}
        if len(own) == 1:                                    # 이 예금에 말한 값이 하나면 비었을 때 그 값으로 채운다
            args[f] = args.get(f) or _json(next(iter(own)))
        elif not own:
            unsaid.add(f)
        value = args.get(f)
        if value is None or own and (f != "base_rate" or any(float(value) == v for v in own)):
            continue
        if f == "base_rate" and any(float(value) == v for v in others) or f == "maturity_date" and str(value) in {_json(v) for v in others} or f == "principal" and value in others:
            dropped[f] = args.pop(f)
            if f == "base_rate" and len(own) == 1:
                args[f] = next(iter(own))
    return args, dropped, unsaid


def _json(value):
    return value.isoformat() if isinstance(value, date) else value


def fill_missing_from_text(args: dict | None, texts: list[str], today: date | None = None, skip: set | frozenset = frozenset()) -> tuple[dict, dict]:
    """계산 도구 인자 중 비어 있는 칸을 사용자가 말한 값으로 채운다. 반환: (채운 인자, 채운 값 {칸: 값}). 모델이 넣은 값은 건드리지 않는다."""
    args = dict(args or {})
    filled: dict = {}
    for fld, value in slots_from_texts(texts, today or date.today()).items():
        if fld in skip:                                      # 다른 예금에 대해 말한 값이다
            continue
        cur = args.get(fld)
        if cur is None or (isinstance(cur, str) and not cur.strip()):
            args[fld] = _json(value)
            filled[fld] = _json(value)
    if not str(args.get("maturity_date") or "").strip() and "maturity_date" not in skip:      # 가입일은 모델이 읽었고 만기는 'N년 만기'로만 말했다
        terms = next((set(f) for f in (extract_facts(x, today or date.today()).terms for x in reversed(texts) if isinstance(x, str)) if f), set())
        try:
            start = date.fromisoformat(str(args.get("start_date")))
        except ValueError:
            return args, filled
        if len(terms) == 1:
            n, unit = terms.pop()
            args["maturity_date"] = filled["maturity_date"] = add_months(start, n * 12 if unit == "year" else n).isoformat()
    return args, filled
