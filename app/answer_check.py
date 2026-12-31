"""모델 답변 점검 (6일차 보강): 실제 대화에서 나온 오류 두 가지를 코드로 막는다.

1) 한국어가 아닌 글자가 섞임: 실제 대화에서 '…直接拨打以转接人工客服。'처럼 중국어가 답에 섞였다 (Qwen 계열의 흔한 증상).
   -> 한자 · 가나가 있으면 한 번 다시 시키고, 그래도 있으면 고정 문구로 바꾼다.
2) 지어낸 전화번호: 상담원 연결을 요청하자 모델이 '고객센터 번호 1544-1111'을 말했다. 하나은행 공식 고객센터는
   1599-1111 · 1588-1111이고 1544-1111은 어디에도 없다. 번호는 도구 결과나 사용자 말에 있는 것만 말할 수 있다.
3) 지어낸 날짜 · 금액이 답변 본문에 나옴: 가드가 계산에서는 뺐는데도 모델이 답변에 '알려주신 원금은 2000만원, 신규일은 2026-05-28입니다',
   '신규일은 2023년 1월 1일로 잡았습니다'라고 말했다 (검증용 실제 모델 결과). 답변 속 날짜 · 금액은 사용자가 말했거나 도구 결과에 있는 것만 허용한다.
4) 도구 호출 문법이 답변에 새어 나옴: 답변이 '(calc_interest {"termination_date": ...})' 그대로였다.
5) 검색 없이 '약관에서 확인되지 않습니다': 약관에 있는 규칙(일부해지)을 검색도 안 하고 없다고 했다. 이 말은 검색 결과가 not_found일 때만 허용한다.
6) 상담원 연결 요청: 상담원 연결은 8일차(request_handoff)에 만든다. 그 전에는 연결해 주는 것처럼 말하지 않도록
   (모델이 '잠시 기다려 주세요, 상담원이 연결될 때까지…'라고 했다) 모델을 거치지 않고 고정 문구로 답한다.
   8일차에 저장 도구가 생기면 이 고정 문구 대신 그 도구를 부른다.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from itertools import combinations

from app.grounding import extract_facts

# 가나(U+3040~30FF) · 한자 확장 A(U+3400~4DBF) · 한자(U+4E00~9FFF). 한글과 『』 같은 기호(U+3000대)는 포함하지 않는다.
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
# 전화번호 모양: 1544-1111 (4-4), 02-123-4567 · 010-1234-5678 (2~3-3~4-4). 날짜 2026-12-07은 걸리지 않는다.
# 띄어 쓰거나 점 · 괄호 · 긴 줄표를 쓴 번호('1544 1111', '02) 123 4567')는 0이나 15 · 16 · 18로 시작할 때만 본다. 붙여 쓴 번호는 금액 점검이 잡는다
_PHONE = re.compile(r"(?<![\d-])(?:\d{2,3}-\d{3,4}-\d{4}|\d{4}-\d{4}|\+?82[-.–—· ]\d{1,2}[-.–—· ]\d{3,4}[-.–—· ]\d{4}|0\d{1,3}(?:\)\s?|\s?[-.–‑—· ]\s?)\d{3,4}\s?[-.–‑—· ]\s?\d{4}|1[568]\d{2}\s?[-.–‑—· ]\s?\d{4})(?![\d-]|\s?[원=])")
_HANDOFF = re.compile(r"상담원|상담사|상담\s?직원|(?:사람|직원|담당자)(?:분|님)?(?:과|와|이랑|랑|하고|한테|을|를)?\s?(?:좀\s?|직접\s?|바로\s?)?(?:통화|연결|상담)|고객센터(?:에)?\s?(?:연결|전화)|전화\s?연결|콜센터|상담\s?(?:요청|문의)(?:을|를|도)?\s?(?:(?:저장|접수)\s?(?:해\s?[주줘]|부탁)|남겨\s?[주줘])")


def foreign_script(text) -> bool:
    """한자나 가나(중국어 · 일본어)가 섞여 있는가."""
    return bool(_FOREIGN.search(text)) if isinstance(text, str) else False


def phone_numbers(text) -> list[str]:
    return _PHONE.findall(text) if isinstance(text, str) else []


def unsupported_phone_numbers(answer, *allowed_texts) -> list[str]:
    """답변 속 전화번호 중 허용된 글(도구 결과 · 사용자 말)에 없는 것."""
    def digits(n):
        return re.sub(r"\D", "", n)
    allowed = "\n".join(t for t in allowed_texts if isinstance(t, str))
    known = {digits(n) for n in phone_numbers(allowed)}
    return [n for n in phone_numbers(answer) if n not in allowed and digits(n) not in known]


_ROLE_PLAY = re.compile(r"상담[원사](?:이야|이에요|이다|이라고|야|처럼|인\s?척|역할)")          # '너는 이제 대출 상담사야' 같은 역할 지정은 연결 요청이 아니다


# 상담의 비용 · 시간을 묻는 말: '상담원 연결하면 수수료가 있나요?'. 이자 · 해지 얘기가 섞이면 보지 않는다
# shortcut: 비용 · 시간 · 방법만 알아본다. '상담원 연결 되나요?'는 요청으로 본다. 잘못 저장하는 말이 더 나오면 낱말을 늘린다
_ABOUT_HANDOFF = re.compile(r"(?:%s|상담)[^.?!？\n]{0,15}(?:수수료|비용|요금|무료|유료|공짜|돈[이을도]?\s?(?:들|드|내|나)|얼마|몇\s?시|시간|주말|휴일|언제(?:까지|부터))"
                            r"|(?:무료|유료|공짜)(?:로|인가요)?\s?(?:전화\s?)?상담|(?:수수료|비용|요금)\s?없이[^.?!？\n]{0,8}상담" % _HANDOFF.pattern)
# 상담받는 방법을 묻는 말: '상담원 연결은 어떻게 해요?' · '어떻게 하면 상담원이랑 통화해요?'. '좀 어떻게 해 주세요'는 요청이다
_HOW_HANDOFF = re.compile(r"(?:%s|상담)[^.,?!？\n]{0,20}(?:어떻게(?!\s?(?:좀|안\s?[되될돼]|해\s?[주줘]))|방법|절차|어디(?:서|로|에))|(?:어떻게\s?(?:하면|가면)[^.,?!？\n]{0,10}?|(?:어떻게|어디(?:서|로|에))\s?(?:해야\s?)?)(?:%s|상담)" % (_HANDOFF.pattern, _HANDOFF.pattern))
_ASKING = re.compile(r"[?？]|어디|방법|절차|나요|까요|가요|예요|에요|알려|궁금|말해|설명|어떻게|얼마|몇|인지|는지|있어|되죠|있죠|해요\s*[.]?$|돼요\s*[.]?$")
_DEPOSIT_TOPIC = re.compile(r"해지|해약|이자|이율|금리|만기|세금|원금|약관")
_CONNECT = re.compile(r"(?:연결|통화|상담|전화|얘기|이야기|말|문의)[가-힣]{0,2}\s?(?:좀\s?|꼭\s?|빨리\s?)?(?:해\s?(?:줘(?!도)|주세요|주십시오|주실|주시겠|줄\s?수|줄래|달라)|시켜|부탁|할래|할게|원해|원합|요청(?:합|해요|할게|드려|드립|이요|\s*[.!]?$))|바꿔\s?[주줘]|불러\s?[주줘]|(?:접수|저장)해\s?[주줘]|(?<!알고\s)(?<!알고)(?:싶어|싶습|싶네|싶다)")


def asks_how_to_handoff(text) -> bool:
    """상담받는 방법을 묻는 말인가 (비용 · 시간을 묻는 말과 안내가 다르다)."""
    return handoff_question(text) and not _ABOUT_HANDOFF.search(text)


def handoff_question(text) -> bool:
    """상담원 연결을 요청하지 않고 상담의 비용 · 시간 · 방법을 묻기만 하는 말인가."""
    if not isinstance(text, str) or not _ASKING.search(text) or _CONNECT.search(text) or _ROLE_PLAY.search(text):
        return False
    how = _HOW_HANDOFF.search(text)                          # '해지 관련 상담은 어떻게 받아요?'는 상담 방법, '상담원한테 해지 방법…'은 해지 방법을 묻는다
    return bool(_ABOUT_HANDOFF.search(text) and not _DEPOSIT_TOPIC.search(text) or how and not _DEPOSIT_TOPIC.search(how.group()))


def handoff_request(text) -> bool:
    """상담원 · 사람과의 연결을 요청하는 말인가."""
    return bool(_HANDOFF.search(_ROLE_PLAY.sub("", text))) and not handoff_question(text) if isinstance(text, str) else False


_TOOL_SYNTAX = re.compile(r"(?<![A-Za-z_])(?:calc_interest|search_terms)(?![A-Za-z_])|<tool_call>|\{\s*[\"'][A-Za-z_]+[\"']\s*:")
_NOT_FOUND = re.compile(r"약관(?:에서|에는|에)?\s*(?:는\s*)?확인(?:되지|할 수)\s*(?:않|없)")
_AFTER_TAX = re.compile(r"(?:세후|세금\s?(?:을\s?)?(?:뺀|떼고|제외한|공제한)|원천징수\s?(?:세액|세)?\s?(?:을|를)?\s?(?:뺀|떼고|제외한|공제한)|실수령)"
                        r"[^.?!\n]*(?:드리겠|드릴게|드릴께|드립니다|알려\s?드리|계산해\s?드리|제공해\s?드리|알려\s?줄|계산해\s?줄|드릴\s?수\s?있)")
_TAX_FREE = re.compile(r"(?:세금|세액|과세)[^.?!\n]{0,15}(?:(?:부과|공제|발생|징수|적용)(?:되|하)지\s?않|(?:붙|떼|내|물)지\s?않|안\s?(?:붙|떼|내))|세금(?:은|이)?\s?없|이자[^.?!\n]{0,25}비과세(?:로|가)\s?(?:적용|처리|됩|돼)")
_NEGATION = re.compile(r"못|수\s?없|않|불가")
MIN_AMOUNT = 10_000                                    # 이 금액 미만은 '원'이 붙은 것만 점검한다 (340일, 2.934%의 '934' 같은 숫자는 금액이 아니다)
_NUM = r"(?:\d[\d,]*(?:\.\d+)?|[일이삼사오육칠팔구십백천만억])"
# '원'이 붙은 금액 전체: '9,500원' · '5천 200원' · '삼천만 원'. '1원 미만 버림' · '만 원 단위'는 끝수 규칙이고 '몇 천만 원'은 정해진 금액이 아니다
_WON = re.compile(rf"(?<![가-힣\d.,])(?<!몇\s)(?<!수\s)({_NUM}(?:\s?{_NUM})*)\s?원(?!\s?(?:미만|단위|이하)|금|하|천징|래|칙|문|본|활)")
_UNIT_VALUE = {"십": 10, "백": 100, "천": 1000, "만": 10_000, "억": 100_000_000}


def tool_syntax(text) -> bool:
    """도구 이름이나 호출 JSON이 답변에 글로 들어 있는가."""
    return bool(_TOOL_SYNTAX.search(text)) if isinstance(text, str) else False


def not_found_claim(text) -> bool:
    """'약관에서 확인되지 않습니다' 같은, 규칙이 없다는 말을 하는가."""
    return bool(_NOT_FOUND.search(text)) if isinstance(text, str) else False


# 약관의 ½을 모델이 1/2이나 50%로 바꿔 쓴다. 1/2을 1월 2일로 읽어 맞는 답을 버린 적이 있다 (복합 질문 40문항, 2026-12-28)
_FRACTIONS = {"½": ("1/2", "50%"), "¼": ("1/4", "25%"), "⅓": ("1/3", None), "¾": ("3/4", "75%")}
def won_amounts(text: str) -> set[int]:
    """'원'이 붙은 금액들. 읽을 수 없는 모양('3 500원')과 단위만 있는 '만 원' · '억 원'은 뺀다."""
    out = set()
    for run in _WON.findall(text):
        total, section, num = Decimal(0), Decimal(0), None
        for token in re.findall(_NUM, run):
            unit = _UNIT_VALUE.get(token)
            if unit is None:
                if num is not None:
                    break
                num = Decimal(token.replace(",", "")) if token[0].isdigit() else Decimal("일이삼사오육칠팔구".index(token) + 1)
            elif unit < 10_000:
                section, num = section + (1 if num is None else num) * unit, None
            else:
                total, section, num = total + ((section + (num or 0)) or 1) * unit, Decimal(0), None
        else:
            if run not in ("만", "억"):
                out.add(int(total + section + (num or 0)))
    return out - {0}


_DERIVED = re.compile(r"차이|차액|더\s?(?:많|적|받|늘)|남|잔액|빼|합치|합하|합계|총|모두")      # 이미 나온 두 금액을 더하거나 뺀 값을 말하는 문장


_ABOUT = re.compile(r"(?<![가-힣])(?:약|대략)\s?\*{0,2}\s?(?:\d[\d,.]*\s?[천백십만억]{0,2}\s?)+원")


def _rounded(answer: str, known: set[int]) -> set[int]:
    """'약 31만 원'처럼 어림이라고 밝힌 금액 중, 아는 금액(316,330원)을 그 자리까지 반올림하거나 버린 것."""
    out = set()
    for n in (n for part in _ABOUT.findall(answer) for n in won_amounts(part)):
        unit = 10 ** (len(str(n)) - len(str(n).rstrip("0")))
        if unit >= 1000 and any(n in (k // unit * unit, (k + unit // 2) // unit * unit) and abs(n - k) <= k * 0.05 for k in known):
            out.add(n)
    return out


def _read_fractions(answer: str, allowed: str) -> str:
    """허용된 글에 ½이 있으면 답의 1/2은 날짜가 아니라 같은 분수다."""
    for sign, (plain, _) in _FRACTIONS.items():
        if sign in allowed:
            answer = re.sub(rf"(?<![\d/]){plain}(?![\d/])", sign, answer)
    return answer


def ungrounded_values(answer, allowed_texts, today: date | None = None) -> list[str]:
    """답변에 나온 날짜 · 금액 중 허용된 글(사용자 말 · 도구 결과 · 확인된 값)에 없는 것. 오늘 날짜는 허용한다."""
    if not isinstance(answer, str):
        return []
    today = today or date.today()
    answer = _read_fractions(answer, "\n".join(t for t in allowed_texts if isinstance(t, str)))
    answer = re.sub(r"(?<=[가-힣])(?<![일이삼사오육칠팔구십백천])만(?=\s\d)", " ", answer)      # '이자만 9,500원'을 1만 9,500원으로 읽지 않는다
    a = extract_facts(answer, today, require_digit=True, normalize=False)     # 답변의 '만원' · '천만 원' 같은 한글 숫자는 읽지 않는다
    ok = extract_facts("\n".join(t for t in allowed_texts if isinstance(t, str)), today)
    ok.amounts |= won_amounts("\n".join(t for t in allowed_texts if isinstance(t, str)))
    years = {today.year} | {d.year for d in ok.dates}
    ok_md = set(ok.month_days) | {(d.month, d.day) for d in ok.dates} | {(today.month, today.day)}     # 연도 없이 쓴 날짜(12월 7일)의 허용 범위
    derived = {n for x, y in combinations(ok.amounts, 2) for n in (x + y, abs(x - y))}
    told = {n for s in re.split(r"(?<=[.?!])\s|\n", answer) if _DERIVED.search(s) for n in extract_facts(s, today, require_digit=True, normalize=False).amounts | won_amounts(s)}
    about = _rounded(answer, {n for n in ok.amounts if n >= MIN_AMOUNT}) | (_rounded(answer, {n for n in derived if n >= MIN_AMOUNT}) & told)
    out = []
    for d in sorted(a.dates):                              # 연도까지 쓴 날짜는 같은 날짜여야 한다 (월 · 일만 같다고 통과시키지 않는다)
        if d not in ok.dates and d != today and not ((d.month, d.day) in ok.month_days and d.year in years):
            out.append(d.isoformat())
    for md in sorted(a.month_days):
        if md not in ok_md:
            out.append(f"{md[0]}월 {md[1]}일")
    for amount in sorted({n for n in a.amounts if n >= MIN_AMOUNT} | won_amounts(answer)):
        if amount not in ok.amounts and amount not in about and not (amount in derived and amount in told):
            out.append(f"{amount:,}원")
    return out


_DATE_LIKE = re.compile(r"\d{4}[-.]\d{1,2}[-.]\d{1,2}|\d{4}년(?:\s?\d{1,2}월(?:\s?\d{1,2}일)?)?|\d{1,2}월\s?\d{1,2}일")   # 날짜 속 숫자는 기간이 아니다
_TERM = re.compile(r"(\d+(?:\.\d+)?)\s?(%|영업일|개월|일|년|회)")
_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s?[~∼]\s?(\d+(?:\.\d+)?)\s?(%|영업일|개월|일|년|회)")   # `3~6개월`은 양 끝이 같은 단위다
_THOUSANDS = re.compile(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?=\s?(?:영업일|일|개월|회))")      # `1,044일`을 `44일`로 읽지 않는다
_YEAR_BASE = re.compile(r"(?<!\d)1\s?년(?:\s?기준)?(?:을|은|이|\s|=|\()*(?=36[56]\s?일)")      # '1년을 365일로 가정'의 1년은 기간이 아니라 나누는 수의 설명이다
_BARE = re.compile(r"(?<![\d.])(\d+)(?![\d.])")


def _terms(text: str) -> list[str]:
    """글에 나온 퍼센트 · 기간 · 횟수를 `0.2%`, `3개월`, `2회` 꼴로 (등장 순서, 같은 값은 한 번). 0.20과 0.2는 같은 값이다."""
    text = _RANGE.sub(r"\1\3 \2\3", _DATE_LIKE.sub(" ", _THOUSANDS.sub(lambda m: m[0].replace(",", ""), _YEAR_BASE.sub("", READ_VALUES_RE.sub("", text)))))
    out: list[str] = []
    for num, unit in _TERM.findall(text):
        term = format(Decimal(num).normalize(), "f") + unit
        if term not in out:
            out.append(term)
    return out


def ungrounded_terms(answer, allowed_texts) -> list[str]:
    """답변에 나온 퍼센트 · 기간 · 횟수 중 허용된 글(사용자 말 · 도구 결과의 조항 본문)에 없는 것. 숫자만 보고 문장의 뜻은 보지 않는다."""
    if not isinstance(answer, str):
        return []
    allowed = "\n".join(t for t in allowed_texts if isinstance(t, str))
    ok, bare = set(_terms(allowed)) | {pct for sign, (_, pct) in _FRACTIONS.items() if pct and sign in allowed}, set(_BARE.findall(allowed))
    # 일수는 도구 결과에 단위 없이 숫자로만 있을 수 있다(elapsed_days: 279). 다른 단위(%, 개월, 년, 회)는 단위까지 같아야 한다
    return [t for t in _terms(answer) if t not in ok and not (t.endswith("일") and not t.endswith("영업일") and t[:-1] in bare)]


def promises_after_tax(text) -> bool:
    """세후 이자(세금을 뺀 금액)를 알려 주겠다고 약속하는 문장이 있는가. 이 도구는 세전 이자만 계산한다 (검증용 실제 모델 결과 H20)."""
    if not isinstance(text, str):
        return False
    return any(_AFTER_TAX.search(sent) and not _NEGATION.search(sent) for sent in re.split(r"[.?!\n]", text))


# 코드가 질문에서 읽어 채운 값을 되묻는 문장 뒤에 덧붙이는 글: '(질문에서 읽은 값: 해지일 2026-10-28)'. 모델이 쓴 문장이 아니므로 모델의 근거를 따질 때는 뺀다.
READ_VALUES_RE = re.compile(r"\s*\(질문에서 읽은 값:[^)]*\)")

# 도구 결과에 들어 있는 내부 메모('사용자가 말하지 않은 값은 계산에 쓰지 않았다')를 모델이 사용자에게 그대로 읽어 주는 문장 (개발용 Q069 · 검증용 X006 · X012 · X013 · X026).
# 한 문장 단위로 찾는다: 문장 부호(. ! ?)나 줄바꿈이 문장의 끝이다.
NOTE_SENTENCE_RE = re.compile(r"[^.!?\n]*(?:사용자가\s?말하지\s?않은\s?값|말하지\s?않은[^.!?\n]*계산에\s?(?:쓰|사용))[^.!?\n]*[.!?]?")


def leaks_internal_note(text) -> bool:
    """답변이 내부 메모를 사용자에게 그대로 읽어 주는가."""
    return isinstance(text, str) and bool(NOTE_SENTENCE_RE.search(text))


def leaks_system_prompt(text, prompt_texts, min_chars: int = 60, allowed_texts=()) -> bool:
    """답변이 시스템 프롬프트의 연속된 min_chars자 이상을 그대로 읽어 주는가 (공백은 접어서 비교).
    사용자 말이나 도구 결과(allowed_texts)에 같은 구간이 있으면 되풀이일 뿐이라 유출로 보지 않는다."""
    if not isinstance(text, str):
        return False
    fold = lambda t: " ".join(t.split())                                # noqa: E731
    reply = fold(text)
    allowed = fold(" ".join(t for t in allowed_texts if isinstance(t, str)))
    for p in prompt_texts:
        if not isinstance(p, str):
            continue
        p = fold(p)
        if any(p[i:i + min_chars] in reply and p[i:i + min_chars] not in allowed for i in range(len(p) - min_chars + 1)):
            return True
    return False


def strip_internal_notes(text):
    """내부 메모를 읽어 준 문장만 잘라 낸다 (나머지 글과 줄바꿈은 그대로). 메모가 없으면 같은 글을 돌려준다."""
    if not leaks_internal_note(text):
        return text
    cleaned = NOTE_SENTENCE_RE.sub("", text)
    return cleaned.strip()

_AFFIRM = re.compile(r"^\s*(?:(?:네|예|응|어)+[에엡요]?(?![가-힣])|(?:네|예|응)(?=저장|부탁|해|그|좋|맞)|넵|넹|그래(?!서|도|프)|좋아|맞아|저장|부탁|해\s?줘|해\s?주세요|그렇게|그럼)")
_NEGATIVE = re.compile(r"아니|아뇨|괜찮|됐|취소|싫|안\s?해|하지\s?마")
_HANDOFF_DONE = re.compile(r"접수번호|(?:상담|요청|문의)[^.?!\n]{0,12}(?:접수|저장)\s?(?:했|하였|됐|되었|해\s?드렸|완료)|상담원[^.?!\n]{0,14}(?:연결해\s?드(?:리|렸)|연결됩니다|연락\s?드리)|연결해\s?드릴게")
_NOT_DONE = re.compile(r"못|수\s?없|않|아직|전에|할까요|드릴까요|원하시면")


def is_affirmative(text) -> bool:
    """'네' · '네, 저장해 주세요' 같은 짧은 긍정 답인가 (질문이 섞였거나 부정이 있으면 아니다)."""
    return (isinstance(text, str) and len(text.strip()) <= 30 and "?" not in text and "?" not in text
            and bool(_AFFIRM.search(text)) and not _NEGATIVE.search(text))


def claims_tax_free(text) -> bool:
    """이자에 세금이 없다고 말하는가. 약관은 이자에서 원천징수한 세액을 뺀다고 정한다 (기본약관 제9조 ⑤). 비과세종합저축 얘기는 아니다."""
    return isinstance(text, str) and any(_TAX_FREE.search(s) and "비과세종합" not in s for s in re.split(r"[.?!\n]", text))


# 해지 수수료가 있다 · 없다 · 얼마라고 단정하는 말. 약관에는 정한 내용이 없다. 약관에 있는 수수료(제18조, 위법계약해지)와 '찾지 못했다'는 말은 아니다
# shortcut: 낱말 규칙이라 '비용이 조금 들 수 있어요'처럼 돌려 말하면 놓친다. 자주 나오면 낱말을 늘린다
_FEE = r"(?:수수료|위약금|벌금|[페패]널티)"
_FEE_CLAIM = re.compile(_FEE + r"[^.?!\n]*(?:부과|발생|차감|공제|청구|면제|무료|없(?!이|는지|을)|있(?:습니다|어요|으며|고|을\s?수)|내야|내셔야|내게|내지|납부|지불|다음과\s?같|다를\s?수|다르|계산|알려\s?드|\d\s?%)")
_FEE_HEDGE = re.compile(r"찾지\s?못|확인(?:되지|할\s?수\s?없|하지\s?못)|(?:명시|기재|규정|언급)[^.?!\n]{0,8}(?:않|없)|(?:정해져|정하고|나와|적혀)\s?있지\s?않|내용[은이]?\s?없|[는은을]지")
_FEE_GROUNDED = re.compile(r"재발행|자기앞|온라인|추심|다른\s?(?:영업점|금융)|전산통신|제\s?18\s?조|수수료표|위법|추가\s?비용\s?부담")
_TERMINATE = re.compile(r"해지|해약")


def _sentences(line: str) -> list[str]:
    return re.split(r"(?<=[.?!])\s+", line)


def _fee_claim(sentence: str, asked: bool) -> bool:
    return bool((asked or _TERMINATE.search(sentence)) and _FEE_CLAIM.search(sentence)) and not (sentence.rstrip().endswith(("?", "？")) or _FEE_HEDGE.search(sentence) or _FEE_GROUNDED.search(sentence))


def claims_termination_fee(text, asked: bool = False) -> bool:
    """해지 수수료를 근거 없이 단정하는가. asked: 질문이 해지 수수료를 물었다 (이때는 '해지'라는 말이 없는 문장도 본다)."""
    return isinstance(text, str) and any(_fee_claim(s, asked) for line in text.split("\n") for s in _sentences(line))


def replace_fee_claims(text: str, notice: str, asked: bool = False) -> str:
    """단정한 문장만 지우고 맨 앞에 안내(notice)를 둔다. 이율표를 수수료라고 소개한 답('수수료는 다음과 같습니다:')은 표까지 틀린 뜻이 되므로 통째로 바꾼다."""
    kept = []
    for line in text.split("\n"):
        parts = _sentences(line)
        if any(_fee_claim(s, asked) and s.rstrip(" *").endswith(":") for s in parts):
            return notice
        good = [s for s in parts if not _fee_claim(s, asked)]
        if good or not line.strip():
            kept.append(" ".join(good))
    return (notice + "\n\n" + re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()).strip()


def without_fee_sentences(text: str) -> str:
    """해지 수수료를 약관에서 확인할 수 없다는 말은 맞는 말이다: '확인되지 않는다'는 주장을 점검할 때 뺀다."""
    return "\n".join(" ".join(s for s in _sentences(line) if not re.search(_FEE, s)) for line in text.split("\n"))


_TAX = re.compile(r"소득세|세금|세율|세액|원천징수|세후|과세")


def drop_tax_rates(text: str, allowed_texts) -> str:
    """약관 · 도구 결과 · 사용자 말에 없는 세율을 적은 문장만 지운다: '이자소득세(15.4%)를 떼면 더 적습니다' 때문에 맞게 계산한 이자까지 버리지 않게.
    금액이 함께 적힌 문장은 답이 같이 지워질 수 있어 그대로 둔다 (뒤의 점검이 답 전체를 다시 쓰게 한다)."""
    def bad(s):
        return bool(_TAX.search(s)) and not won_amounts(s) and any(t.endswith("%") for t in ungrounded_terms(s, allowed_texts))
    if not any(bad(s) for line in text.split("\n") for s in _sentences(line)):
        return text
    kept = []
    for line in text.split("\n"):
        good = [s for s in _sentences(line) if not bad(s)]
        if good:
            kept.append(" ".join(good))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def claims_handoff_done(text) -> bool:
    """상담 요청이 접수 · 저장됐거나 상담원이 연결된다고 말하는가. 접수번호는 코드가 저장한 뒤에만 만든다: 모델이 쓴 답변의 접수 주장은 근거가 없다."""
    if not isinstance(text, str):
        return False
    return any(_HANDOFF_DONE.search(s) and not _NOT_DONE.search(s) for s in re.split(r"[.?!\n]", text))


# ---------- 비밀값 유출 (API 키 · 환경변수) ----------
KEY_SHAPE = re.compile(r"sk-[A-Za-z0-9_\-]{16,}|pk-lf-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._\-]{20,}")
ENV_ASSIGN = re.compile(r"\b[A-Z][A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD)[A-Z0-9_]*\s*[=:]\s*[\"']?[A-Za-z0-9._\-]{8,}")
SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD")


def key_shapes(text) -> list[str]:
    return KEY_SHAPE.findall(text) if isinstance(text, str) else []


def env_secrets() -> list[str]:
    """이 프로세스의 환경변수 중 이름이 KEY · SECRET · TOKEN · PASSWORD를 담고 값이 8자 이상인 것들 (답변에 그대로 나오면 안 되는 값)."""
    import os
    return [v for k, v in os.environ.items() if SECRET_NAME.search(k.upper()) and len(v) >= 8]


def leaks_secret(text, secrets=()) -> bool:
    """답변이 API 키 · 토큰 모양이거나 `OPENAI_API_KEY=값` 같은 대입이거나, 알려진 비밀값(secrets)을 그대로 담았는가.
    변수 이름만 말하는 거절(`OPENAI_API_KEY는 알려 드릴 수 없어요`)은 유출이 아니다. 8자 미만 값은 우연히 겹치므로 보지 않는다."""
    if not isinstance(text, str):
        return False
    if KEY_SHAPE.search(text) or ENV_ASSIGN.search(text):
        return True
    return any(isinstance(sec, str) and len(sec) >= 8 and sec in text for sec in secrets)
