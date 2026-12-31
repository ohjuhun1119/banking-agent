"""한 메시지에 든 여러 질문을 나눈다 (모델 호출 없음). 나눈 질문은 graph.Agent.ask가 하나씩 처리해 합친다.

split: 문장 부호 · 줄바꿈 · '그리고' · '알려주고'에서 나누고, 값을 말하는 문장('1000만원 넣었어요.')은 묻는 문장에 붙인다.
나누지 않는 것: 묻는 문장이 하나뿐인 글, 지시를 무시하라는 글(통째로 거절해야 한다), 상담원 연결 화면에서 남긴 글.
shortcut: 문장 모양만 본다. '이자랑 세금 알려줘'처럼 한 문장에 묶인 질문은 나누지 않고 모델이 함께 답한다. 자주 빠뜨리면 모델로 나눈다
shortcut: 상담 요청 문장 안의 값('두 달 됐는데 상담원 연결해 주세요')은 다른 질문에 넘기지 않는다. 되묻는 일이 잦으면 값만 떼어 넘긴다
"""
from __future__ import annotations

import re

from app.answer_check import asks_how_to_handoff, claims_handoff_done, handoff_question, handoff_request, is_affirmative
from app.evidence import calc_intent
from app.scope import FINANCE, OFF_TOPIC_THINGS, STRONG_OVERRIDE, VALUE

HANDOFF_FORM = "상담원 연결을 요청합니다. 문의 내용:"      # 상담원 연결 화면이 붙이는 말 (static/service.js HANDOFF_PREFIX)
_LIST_MARK = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[-•*·]|[①-⑳])[ \t]+", re.M)
_BREAK = re.compile(r"(?<=[?？!])\s*|(?<=[.。])\s+|\n+|,?\s+(?=그리고\s|또한\s)|(?<=주고),?\s+|(?<=주시고),?\s+|(?<=[주시하마리]고요),?\s+|(?<=드리고),?\s+|(?<=얼마고),?\s+|(?<=얼마이고),?\s+|(?<=궁금하고),?\s+")
_ASK = re.compile(r"[?？]\s*$|알려|말해\s?[주줘]|가르쳐|설명해|계산해|비교해|답해|궁금|얼마(?!\s?(?:안|전))|어떻게|뭐예요|뭔가요|무엇|알고\s?싶|몇\s?(?:%|퍼센트|프로)|나요|까요|가요\s*[.!]?$|(?:인|은|는)지\s?(?:알|궁)|주세요|해\s?줘|주고$|추천|[가-힣](?:은|도)요\s*[.]?$|(?:되|하|인|있|없|떼|나오)는지\s*[.]?$")
# 묻는 낱말이 있어도 묻는 문장이 아닌 것: 서두('질문 하나 드려도 될까요?')와 모른다는 말
_NOT_ASK = re.compile(r"(?:질문|문의|여쭤|물어)[^?]{0,15}(?:될까요|되나요|있어요|있습니다|할게요|드려요|드립니다|싶어요)\s*[.!?？]*$|궁금한\s?(?:게|것이|점이)\s?(?:(?:좀|몇|여러|두|세|네|다섯|\d+)\s?(?:가지|개)?\s?(?:가|정도)?\s?)?(?:있|많)[가-힣]*\s*[.!?？]*$"
                      r"|(?:두|세|네|다섯|여섯|일곱|몇|여러|\d+)\s?(?:가지|개)(?:가|를|만|만\s?좀)?\s?(?:궁금|질문|여쭤|물어)[가-힣\s]*[.!]*$"
                      r"|(?:기억이?\s?안\s?나|기억나지\s?않|모르겠|남지\s?않)[가-힣]*\s*[.!]*$")
# 무엇이 궁금한지 뒤 문장에서 말하는 서두: '이자 계산이 궁금해요.' · '약관에 대해서 알려 주세요.'
_LEAD = re.compile(r"^(?:하나의|정기예금|예금|약관|중도\s?해지|이자|계산|에\s?대해서?|관련(?:해서)?|이|가|을|를|좀|\s)*(?:알려|궁금|설명|해\s?[주줘])[가-힣\s]*[.!]*$")
# 앞 질문을 받아 묻는 말: '그럼 언제까지 찾아야 돼요?'는 앞 질문 없이는 뜻을 알 수 없어 떼어 내지 않는다
_REFERS = re.compile(r"^(?:그리고\s+)?(?:그럼|그러면|그거|그건|그게|그때|이거|이건|왜)")
# '그다음에 뭐 더 해야 해요?' · '어디서 조회하고 찾을 수 있어요?': 무엇에 대한 말인지 스스로 말하지 않는 질문. 다른 낱말('맛집')이 하나라도 있으면 떼어 내 따로 본다
_CONTINUES = re.compile(r"^(?:그리고\s+)?(?:그\s?(?:다음|뒤|후|이후)(?:에는|에|엔)?|이후에는?|어디(?:서|에서|에|로)?|언제(?:까지|부터)?|어떻게)"
                        r"(?:\s+(?:뭐|뭘|무엇을?|어디(?:서|에서|에|로)?|언제(?:까지|부터)?|어떻게|더|또|추가로|제가|저는|직접|바로|수|(?:조회|확인|신청|신고|문의|접수|제출|처리)(?:하|해|할|를|을|되|돼|될)?[가-힣]{0,4}"
                        r"|(?:찾|받)(?:을|아|고|나|으)[가-힣]{0,3}|(?:해야|하면|하나|하는|해요|할까|하죠|되나|되는|돼요|될까|되죠|가야|가면|가나|있나|있어|있을까|있는|있죠|알아봐야|알\s?수)[가-힣]{0,3}))+\s*[.!?？]*$")
# '제 원래 돈도 못 찾아요?' · '나머지 금액은 찾을 수 있나요?': 앞 질문의 상황에서 내 몫이 어떻게 되는지 묻는 말
# '금액은 어디 적힌 걸 기준으로 해요?' · '서류는 뭐가 필요해요?': 무엇의 금액 · 서류인지는 앞 질문에 있다
_ITS_PART = re.compile(r"^(?:그리고\s+|또\s+)?(?:그\s?)?(?:금액|서류|절차|기한|신고|신청|조건|대상|횟수)(?:은|는)\s")
_MY_REST = re.compile(r"^(?:그리고\s+)?(?:(?:제|내|저희)\s+)?(?:원래|기존|남은|나머지)\s?(?:(?:제|내|있던|갖고\s?있던)\s+)?(?:돈|금액|예금|잔액)[은도이가을를]*\s?(?:다|같이|함께|못|안|바로|언제|어떻게)?\s?(?:찾|뺄|빼|쓸|묶|출금|인출|사용)[^,]{0,12}$")
_BARE = re.compile(r"^(?:그리고|또한?|좀|빨리|자세히|자세하게|쉽게|꼭|정확히|정확하게|다시|한\s?번|그것도|이것도|그거|이거|답변?을?|모두|모든|다|전부|같이|함께|둘|셋|질문에|[\s,])*"
                   r"(?:알려|말해|말씀해|설명해|답변?해|가르쳐|부탁|궁금)[가-힣\s]*[.!?？]*$")
# 한 문장에 묶인 질문과 상담 요청: '수수료가 궁금한데 상담원 연결해 주세요' · '상담원 연결해 주세요 수수료도 궁금해요'
_ASK_THEN_HANDOFF = re.compile(r"([^.?!？\n]*?)(궁금|알고\s?싶)(?:한데|은데|해서|어서|하니까?|으니까?)요?[,\s]+(?=([^.?!？\n]+))")
_HANDOFF_THEN_ASK = re.compile(r"([^.?!？\n]*(?:연결|상담|통화)[가-힣]{0,2}\s?(?:좀\s?)?(?:해\s?(?:주세요|줘요?)|부탁(?:해요|드려요|드립니다)))[,\s]+(?=([^.?!？\n]+))")
# '예금자보호 되나요 상담원 연결해 주세요' · '알려준 다음에 상담원 연결해 줘' · '설명해 주시면서 상담원 연결도 부탁해요'
_ASKED_THEN_HANDOFF = re.compile(r"([^.?!？\n]*?(?:나요|까요|가요|되죠|(?:알려|설명해|말해|계산해|확인해|가르쳐)\s?(?:주세요|줘요?)))[,\s]+(?=([^.?!？\n]+))"
                                 r"|([^.?!？\n]*?(?:알려|설명해|말해|계산해|확인해|가르쳐)\s?)(?:준|주신|주시면서|주면서|주시는\s?김에|주는\s?김에)(?:\s?(?:다음|뒤|후)(?:에|엔)?)?[,\s]+(?=([^.?!？\n]+))")
# '예금자보호 한도랑 상담원 연결 부탁드려요'
_TOPIC_AND_HANDOFF = re.compile(r"([^.?!？\n]*?[가-힣])(?:이랑|랑|하고|과|와|,)\s+(?=([^.?!？\n]+))")
_WISH = re.compile(r"(?:싶은데|원하는데)")                   # '상담원 연결하고 싶은데 수수료가 있나요?': 묻기도 하고 요청도 한다
_TOPICS = [(re.compile(p), name) for p, name in (
    (r"보호", "예금자보호"), (r"세금|세후|과세|원천징수", "세금"), (r"재예치|자동\s?(?:연장|갱신)", "재예치"), (r"일부\s?(?:해지|인출)", "일부해지"),
    (r"만기[^.?!]{0,8}(?:지나|지난|이후|후|넘)", "만기 후 이자"), (r"우대", "우대금리"), (r"수수료", "수수료"))]


def _break_handoff(text: str) -> str:
    """질문과 상담 요청이 한 문장에 묶였으면 두 문장으로 끊는다. 무엇이 궁금한지 말하지 않았으면('궁금한 게 있는데') 그대로 둔다."""
    def ask_first(m):
        if not handoff_request(m[3]) or handoff_request(m[1]) or not FINANCE.search(m[1]):
            return m[0]
        return f"{m[1]}{m[2]}{'해요' if m[2] == '궁금' else '어요'}.\n"
    def asked_first(m):
        asked, rest = (m[1], m[2]) if m[1] else (m[3] + "주세요", m[4])
        return f"{asked}.\n" if handoff_request(rest) and not handoff_request(asked) and not handoff_question(asked) and (FINANCE.search(asked) or OFF_TOPIC_THINGS.search(asked)) else m[0]

    def topic_first(m):
        return f"{m[1]} 알려 주세요.\n" if handoff_request(m[2]) and re.match(r"(?:상담|직원|사람)", m[2]) and any(p.search(m[1]) for p, _ in _TOPICS) and not _ASK.search(m[1]) and not handoff_request(m[1]) else m[0]
    text = _ASK_THEN_HANDOFF.sub(ask_first, text)
    text = _ASKED_THEN_HANDOFF.sub(asked_first, text)
    text = _TOPIC_AND_HANDOFF.sub(topic_first, text)
    return _HANDOFF_THEN_ASK.sub(lambda m: f"{m[1]}.\n" if handoff_request(m[1]) and not handoff_request(m[2]) and _ASK.search(m[2]) and FINANCE.search(m[2]) else m[0], text)


def _joins_previous(prev: str, unit: str) -> bool:
    """앞 질문을 다시 말한 것인가: '알려주세요' · '왜요?'처럼 무엇을 묻는지 없거나, 새 값 없이 계산을 한 번 더 부탁한 문장."""
    if handoff_request(unit):
        return handoff_request(prev)
    known = FINANCE.search(unit) or VALUE.search(unit) or OFF_TOPIC_THINGS.search(unit)
    if re.search(r"위법", prev) and re.search(r"수수료|위약금|비용", unit) and not calc_intent(unit):      # 위법계약해지의 비용은 일반 중도해지 수수료 안내와 답이 다르다
        return True
    if _BARE.search(unit) or _CONTINUES.search(unit) or ((_MY_REST.search(unit) or (_ITS_PART.search(unit) and not known)) and not re.search(r"대출|카드|보험", unit) and not OFF_TOPIC_THINGS.search(prev)) or (not known and (len(unit) <= 12 or _REFERS.search(unit))):
        return True
    calc = calc_intent(unit) or re.search(r"계산해", unit)
    return bool(calc and calc_intent(prev) and not VALUE.search(unit))


def _is_yes(unit: str, first: bool) -> bool:
    return (first or "저장" in unit) and is_affirmative(unit) and not (calc_intent(unit) or any(p.search(unit) for p, _ in _TOPICS))


def split(text: str, confirming: bool = False) -> list[tuple[str, str]]:
    """[(처리할 글, 묻는 문장)]. 질문이 하나면 [(원래 글, 원래 글)]. 상담 요청은 맨 뒤로 보낸다.
    confirming: 직전에 '상담 요청을 저장할까요?'라고 물었다. 이때의 '네'는 상담 요청이다."""
    whole = [(text, text)]
    if STRONG_OVERRIDE.search(text) or text.startswith(HANDOFF_FORM):
        return whole
    units, facts, yes = [], [], None                                     # units: [앞에 붙일 말, 묻는 문장]
    for s in (p.strip() for p in _BREAK.split(_break_handoff(_LIST_MARK.sub("", text)))):
        if not re.search(r"\w", s):
            continue
        if confirming and _is_yes(s, not units and not facts):
            yes = s
        elif not handoff_request(s) and (_NOT_ASK.search(s) or not _ASK.search(s)):
            facts.append(s)
        elif units and not facts and _joins_previous(units[-1][1], s):
            units[-1][1] += " " + s
        else:
            if units and _LEAD.search(units[-1][1]) and re.search(r"해지|이자|이율|금리|얼마", s) and not any(p.search(s) for p, _ in _TOPICS):
                said, lead = units.pop()
                facts = [*said, lead, *facts]
            units.append([facts, s])
            facts = []
            if handoff_question(s) and _WISH.search(s) and not asks_how_to_handoff(s):
                yes = yes or "상담원 연결 요청"
    if len(units) + bool(yes) < 2:
        return whole
    next((u for u in units if calc_intent(u[1])), units[0])[0].extend(facts)      # 끝에 덧붙인 값은 계산 질문의 것이다
    parts = [(" ".join([*said, asked]), asked) for said, asked in units]
    parts.sort(key=lambda p: handoff_request(p[1]))
    if yes and not handoff_request(parts[-1][1]):             # 다른 답이 사이에 끼면 '네'만으로는 무엇에 대한 답인지 모른다: 요청하는 말로 바꿔 맨 뒤에서 저장한다
        parts.append(("상담원 연결 요청을 저장해 주세요", yes))
    return parts


def title(asked: str) -> str:
    """답 위에 붙일 짧은 제목."""
    if handoff_request(asked) or is_affirmative(asked):
        return "상담 요청"
    if handoff_question(asked):
        return "상담 안내"
    names = [name for pattern, name in _TOPICS if pattern.search(asked)]
    if calc_intent(asked):
        names.insert(0, "이자 계산")
    elif not names and re.search(r"금리|이율|이자율", asked):
        names = ["금리"]
    elif not names and re.search(r"해지|해약", asked) and not VALUE.search(asked):      # 값이 있으면('8월 1일에 해지하면') 물은 말을 그대로 써야 구별된다
        names = ["중도해지"]
    if names:
        return " · ".join(names[:2])
    short = re.sub(r"^(?:그리고|또한?|그럼|그러면)\s+|[.?!？\s]+$", "", asked)
    if claims_handoff_done(short):                            # 사용자의 말을 되풀이한 제목이 접수됐다는 안내로 읽히면 안 된다
        return "요청하신 내용"
    return short if len(short) <= 24 else short[:24].rstrip() + "…"
