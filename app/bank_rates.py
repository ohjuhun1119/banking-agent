"""은행별 예금 · 적금 금리 안내 (금융감독원 '금융상품한눈에' 오픈 API). 모델을 거치지 않고 코드가 묻고 답한다.

은행을 말하지 않으면 되묻고, 은행 · 상품 종류 · 기간은 대화 동안 기억한다 (AgentState.rate).
API 이용약관 제9조: 받은 정보를 복제 · 저장 · 전송할 수 없고 출처를 표시해야 한다. 그래서 질문마다 새로 받고, 답은 화면에만 보낸다.
대화 기록 · 이력 · 트레이스 · 모델에는 답 대신 '무엇을 안내했다'는 메모(saved)만 남긴다.
설정: FINLIFE_API_KEY. 비우면 이 기능 전체가 꺼지고 예전처럼 동작한다.
shortcut: 낱말 규칙으로 질문을 알아본다. 놓치는 말투가 많아지면 모델이 부르는 도구로 바꾼다
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from datetime import date

from app import bank_calc, progress
from app.evidence import calc_intent
from app.scope import GREETING, STRONG_OVERRIDE

URL = "https://finlife.fss.or.kr/finlifeapi/{service}.json"
KINDS = {"deposit": ("정기예금", "depositProductsSearch"), "savings": ("적금", "savingProductsSearch")}
TIMEOUT = 10
COMPARE_TERM = 12          # 비교할 때 기간을 말하지 않으면 쓰는 기간 (답에 밝힌다)
MAX_ROWS = 10
HANA = "하나은행"
# 이름: (질문과 API 회사 이름에서 찾는 말, 은행을 되물은 직후에만 알아듣는 짧은 말)
BANKS = {name: (re.compile(full, re.I), re.compile(short, re.I) if short else None) for name, full, short in (
    ("KB국민은행", r"국민은행|국민\s?(?=(?:정기\s?)?(?:예금|적금))|\bKB(?!\s?(?:국민\s?)?(?:카드|증권|손해|손보))", r"국민|(?<![가-힣])국은"), ("신한은행", r"신한(?!\s?(?:카드|투자|증권|라이프|저축))", None),
    ("우리은행", r"우리은행", r"우리(?!\s?(?:아이|애|집|가족|엄마|아빠|부모|회사))"), (HANA, r"하나은행|하나의\s?정기예금|하나\s(?:정기\s?)?예금", r"하나"), ("NH농협은행", r"(?:\bNH|농협)(?!\s?(?:농협\s?)?(?:카드|손해|생명|투자))", None),
    ("IBK기업은행", r"기업은행|\bIBK(?!\s?(?:기업\s?)?(?:카드|투자|증권|연금))", r"기업|(?<![가-힣])기은"), ("카카오뱅크", r"카카오\s?뱅크|카뱅", r"카카오"), ("케이뱅크", r"케이\s?뱅크|케뱅|K\s?뱅크", None),
    ("토스뱅크", r"토스\s?뱅크|토뱅", r"토스"), ("SC제일은행", r"제일은행|스탠다드\s?차타드|\bSC(?![A-Za-z])", r"제일"), ("Sh수협은행", r"수협", None),
    ("KDB산업은행", r"산업은행|\bKDB", r"산업|(?<![가-힣])산은"), ("iM뱅크", r"아이엠\s?뱅크|iM\s?뱅크|대구은행", r"대구"), ("부산은행", r"부산은행", r"부산"),
    ("경남은행", r"경남은행", r"경남"), ("광주은행", r"광주은행", r"광주"), ("전북은행", r"전북은행", r"전북"), ("제주은행", r"제주은행", r"제주"))}
_OTHER_FIRMS = re.compile(r"저축은행|신협|새마을\s?금고|우체국|상호금융")
_RATE = re.compile(r"금리|이율|이자율|이자[^.?!]{0,6}(?:많이|높)|높은\s?이자|(?:예금|적금)[^.?!]{0,12}(?:추천|비교)")
# 금리라는 말이 있어도 다른 질문인 것: 해지 · 만기 후 이율, 이미 가입한 금리, 다른 상품, 뜻과 이유
_NOT_RATE = re.compile(r"해지|해약|깨[면서]|깰|중도|인출|만기[^.?!]{0,8}(?:지나|지난|이후|후|넘)|기본금리(?![^.?!]*(?:제일|가장|높은|센|쎈))|약정|차등|기준금리|환율|대출|담보|전세|신용|카드(?!\s?실적)|청약|연금|펀드|세금|소득세|세율|세후|(?<!비)과세|비과세(?!\s?적금)|원천징수"
                       r"|넣었(?!을\s?때)|넣어\s?[둔뒀]|가입했|가입한|뜻|왜|재예치|연장|바뀌|바꾸(?!고)|변경|게시|공지|통지|고지|언제|휴일|주말|다음\s?날")
_ASKS_MEANING = re.compile(r"무엇|뭐예요|뭔가요|적용")      # 은행도 상품 종류도 없으면 뜻이나 규칙을 묻는 질문이다
_COMPARE = re.compile(r"비교|은행별|여러\s?은행|모든\s?은행|은행\s?(?:전체|전부|모두)|(?:다른|딴)\s?(?:은행|데|곳|거|것)|^\s*(?:또|더)\s?(?:없|있|보여|알려)|제일\s?(?=높|낮|많|좋|큰|이자)|가장|(?:높은|좋은|많이\s?주는)\s?(?:곳|은행|순|데|거|것)|어디|순위")
_ANY_BANK = re.compile(r"아무|상관\s?없|전체|전부|모두|다\s?(?:보여|알려)|모르|몰라")
_TERMS_TOPIC = re.compile(r"해지|해약|깨|이자|약관|계산|일부|재예치|만기")
_TRANSFER = re.compile(r"(?:계좌|통장|은행|뱅크)(?:으로|로)[^.?!]{0,8}(?:이체|송금|받|옮|보내)|계좌로|통장으로")       # '신한은행 계좌로 받을 수 있나요?'는 받는 방법
# 이어 묻는 말에 은행 · 종류 · 기간 말고 더 있어도 되는 말. 이 밖의 말이 남으면 다른 질문이다 ('예금자보호 되나요?')
_FILLER = re.compile(r"아니[다요]?|그럼|그러면|그리고|혹시|정기|예금(?!자)|적금|금리|이율|이자율|\d{1,3}\s?(?:년|개월|달)|반년|짜리|기준|기간|상품|은행|우대|조건|뭐|얼마나|얼마|이자|이랑|랑|하고|이나|나|데|에서|에|가입|했|겠|어때|어떻게|돼|되|알려|보여|부탁|찾아|비교|해\s?[주줘]|주세요|세요|줘|줄래|궁금|입니다|이에요|예요|에요|이요|인데|으로|거|것|네|음|아|잘|좀|만|쪽|있|어|높아|꺼|[은는이가을를의도로요해다]")
# 금리라는 말 없이 상품만 찾는 말: '적금 알려줘' · '예금 상품 뭐 있어?' · '적금 들고 싶어'
_BROWSE = re.compile(r"\d[\d,]*\s?(?:천|백)?만\s?원|넣고|들고|들까|들려|들래|가입|추천|소개|설명|종류|목록|정보|관련|대해서?|어떤|무슨|좋은|괜찮은|있나|있을까|있니|있는지|싶|하려|하고|할래|할까|할게|시작|만들|문의|안내|찾고|찾는|볼래|볼까|지금|요즘|새로|저|나도|[고서다야니]")
# 적금은 약관 자료가 없어 놓치면 거절로 끝난다. 금리로 답이 되지 않는 이런 말이 없으면 모두 금리 안내로 받는다 ('청년 적금' · '적금 상담받고 싶어요')
_NOT_SAVINGS_RATE = re.compile(r"방법|대상|자격|서류|한도|보호|자동이체|차이|어떻게|납입|미납|상담원|직원|사람|비밀\s?번호|통장|도장|인감|서명|명의|양도|상속|증명서|휴면|비과세|신분증|중복|이체일|분실|잃어|잊어|주소|전화번호|압류|대리인|대신|발급|비번|절차|오류|에러|로딩|잠[겼김]|먹통|줄이|줄일|줄여|늘리|늘릴|늘려|안\s?(?:떠|뜨|뜬|넘어|열|눌)|(?<![모만])든\s?적금"
                               # 만들 수 있는지 · 해야 하는지만 묻는 말. '미성년자 적금 추천해줘' · '비대면 적금 알려줘'는 상품을 찾는 말이다
                               r"|^(?!.*(?:추천|알려|보여|찾아|소개|좋)).*(?:(?:미성년|외국인|법인|앱|영업점|창구|비대면|인터넷|온라인|몇\s?개|여러\s?개|꼭).*(?:수\s?있|되나|될까|돼|가능|하나요|해야|필요|만드|만들))")
ASK = "어느 은행의 {kind} 금리를 찾으세요? 은행 이름을 알려 주세요. 여러 은행을 보려면 '비교해줘'라고 답해 주세요."
_ASK_MARK = "어느 은행의"
# '적금 금리 알려줘'처럼 다 갖춘 새 질문은 앞에서 말한 은행을 이어 쓰지 않고 묻는다. '적금은요?' · '적금도 알려줘' · '그 은행 적금 알려줘'는 이어 묻는 말이다
_NEW_ASK = re.compile(r"^(?!.*(?:그럼|그러면|거기|여기|그\s?은행|이\s?은행|같은|(?:예금|적금)(?:\s?(?:금리|이율|상품))?(?:도|은|는)(?![가-힣]))).*(?:알려|보여|찾아|추천|소개|궁금|뭐|있어|있나|얼마|(?:예금|적금)(?:\s?(?:금리|이율))?\s*$)", re.S)
UNREAD = "은행 이름을 알아듣지 못했어요. "
# 은행을 물었는데 돌아온 한 낱말이 은행도 다른 질문도 아니면 오타로 보고 다시 묻는다 ('구김ㄴ')
_OTHER_WORD = re.compile(r"[?？!]|예금|적금|이자|금리|해지|해약|약관|만기|세금|수수료|한도|보호|대출|카드|상담|직원|비밀|압류|상속|통장|도장|취소|그만|됐|필요\s?없|괜찮|추천|메뉴|날씨|주식|코인")
ASK_CALC = "어느 은행 예금인가요? 은행 이름을 알려 주시면 중도해지 이자를 계산해 드릴게요."
NOTE_MARK = "금리를 안내함)"
SOURCE = ("출처: 금융상품통합비교공시시스템(금융감독원) 금융회사 상품정보, finlife.fss.or.kr{month}. 세전 연 이자율이고, "
          "최고 금리는 우대 조건을 모두 채웠을 때예요. 바뀌었을 수 있으니 가입 전에 은행에서 확인해 주세요.")
FAIL = "금리 정보를 불러오지 못했어요. 잠시 후 다시 물어봐 주시거나 금융감독원 금융상품한눈에(finlife.fss.or.kr)에서 확인해 주세요."
NOT_READY = ("{what} 아직 안내해 드릴 수 없어요. 지금은 은행별 예금 · 적금 금리와 정기예금 중도해지 이자, "
             "하나은행 『하나의 정기예금』의 약관만 안내해요. 해당 은행에 문의해 주세요.")
ONE_BANK = "중도해지 이자는 한 번에 한 은행씩 계산해요. {banks} 중 한 곳을 넣어 다시 물어봐 주세요. 예: {first} 예금 중도해지하면 이자 얼마예요?"
_TERMINATE = re.compile(r"해지|해약|깨[면서고]|깰|깨[도지]|중도")
# 해지라는 말이 있어도 이자나 이율을 묻는 것이 아닌 질문
_NOT_CALC = re.compile(r"일부|부분|분할|긴급|담보|대출|약관|세금|보호|재예치|수수료|외화|달러|청약|방법|어디서|서류|대리|적금|적립|취소|만기\s?(?:해지|이자)|(?:이미|그동안|먼저)[^.?!]{0,6}받")
OTHER_FIRM = "저축은행 · 신협 · 새마을금고 같은 곳의 금리는 아직 안내해 드릴 수 없어요. 지금은 은행의 예금 · 적금 금리만 안내해요."


def enabled() -> bool:
    return bool((os.environ.get("FINLIFE_API_KEY") or "").strip())


def find_banks(text: str, short: bool = False) -> list[str]:
    """short: 되물은 뒤의 '하나요' · '국민'. 다른 말이 섞였으면 쓰지 않는다 ('하나만 알려줘' · '우리 아이 적금')."""
    short = short and _only_slots(text) and not re.search(r"하나만|하나씩", text)
    return [name for name, (full, brief) in BANKS.items() if full.search(text) or (short and brief and brief.search(_COMPARE.sub(" ", text)))]


_WITHOUT = (r"\s?(?:은행|뱅크)?(?:이|가|은|는|도|거|것|꺼)?\s?((?:정기\s?)?(?:예금|적금))?\s?(?:금리)?(?:은|는|이|가|도)?\s?"
            r"(?:말고도?|빼고|아니고|아니라|제외(?:하고|한|하면)?|대신)(?:\s?(?:요|는요?|은요?)(?![가-힣]))?")


# 은행 이름 없이 '말고' · '거기 말고 국민': 방금 보여 준 은행을 빼 달라는 말
_NOT_THAT = re.compile(r"^\s*(?:(?:거기|여기|이거|그거|저거|[이그저]\s?(?:은행|거|것|곳)|방금\s?(?:거|것|은행))\s?)?(?:은|는)?\s?(?:말고도?|빼고|아니고|제외(?:하고)?)(?:\s?(?:요|는요?|은요?)(?![가-힣]))?")


def _drop_banks(text: str, short: bool) -> tuple[list[str], str]:
    """'하나은행이랑 신한 말고 …': 빼 달라는 은행과 그 말을 지운 글. '하나은행 예금 말고 적금은?'은 은행이 아니라 상품을 바꾸는 말이다. short: 짧은 이름('하나 말고')도 읽는다."""
    for full, brief in BANKS.values():
        m = re.search(f"(?:{full.pattern}{'|' + brief.pattern if short and brief else ''}){_WITHOUT}", text, re.I)
        if not m or (m[1] and find_kinds(text[:m.start()] + text[m.end():])):
            continue
        head = text[:m.start()]
        listed = re.search(r"(?:\S*?(?:은행|뱅크|신한|농협|수협)\s?(?:이랑|랑|하고|과|와|,|·)\s?)+$", head)      # 함께 빼 달라고 늘어놓은 은행
        cut = listed.start() if listed else m.start()
        named = text[cut:m.end()]
        return [n for n, (f, b) in BANKS.items() if f.search(named) or (short and b and b.search(named))], (text[:cut] + " " + text[m.end():]).strip()
    return [], text


def find_term(text: str) -> int | None:
    m = re.search(r"(?<!\d)(\d{1,2})\s?년(?:\s?(\d{1,2})\s?개월)?", text)
    if m:
        return int(m.group(1)) * 12 + int(m.group(2) or 0)
    m = re.search(r"(?<!\d)(\d{1,3})\s?(?:개월|달)", text)
    return int(m.group(1)) if m else 6 if "반년" in text else None


def _only_slots(text: str) -> bool:
    """은행 · 종류 · 기간만 말한 글인가."""
    for full, short in BANKS.values():
        text = full.sub(" ", text)
        text = short.sub(" ", text) if short else text
    return not re.search(r"\w", _FILLER.sub(" ", _ANY_BANK.sub(" ", _COMPARE.sub(" ", text))))


def _wants_product(text: str, banks: list[str], kinds: list[str]) -> bool:
    """은행이나 예금 · 적금만 말하고 다른 것은 묻지 않았는가. 뜻을 묻는 말과 『하나의 정기예금』 설명은 약관으로 답한다."""
    if not (kinds or [b for b in banks if b != HANA]) or re.search(r"하나의\s?정기예금", text) or (calc_intent(text) and "savings" not in kinds):
        return False
    if re.search(r"무엇|뭐예요|뭐야|뭔가요|뭔지|뭐죠", text) and not (banks or re.search(r"상품|종류", text)):
        return False
    if "savings" in kinds and not _TERMS_TOPIC.search(text) and not _NOT_SAVINGS_RATE.search(text):
        return True
    return not ("설명" in text and kinds == ["deposit"]) and _only_slots(_BROWSE.sub(" ", text))


def find_kinds(text: str) -> list[str]:
    return [k for k, pattern in (("deposit", r"예금(?!자)"), ("savings", r"적금")) if re.search(pattern, text)]


def _typo(text: str) -> bool:
    return bool(re.fullmatch(r"\S{1,8}", text.strip())) and not _OTHER_WORD.search(text) and not GREETING.search(text)


def plan(text: str, last_reply: str, memory: dict | None, today: date | None = None) -> dict | None:
    """이 질문에 금리 안내가 답할 것인가. 아니면 None. {"say": 문장}, {"calc": 다른 은행의 중도해지 이자 계산}, {"resume": 하나은행이라는 답을 붙인 앞의 이자 질문} 또는 {"banks", "kinds", "term", "compare", "ask"}.
    last_reply: 직전 답. memory: 앞에서 말한 은행 · 종류 · 기간."""
    if not enabled() or STRONG_OVERRIDE.search(text):
        return None
    memory = memory or {}
    said, (dropped, text) = text, _drop_banks(text, "kinds" in memory or NOTE_MARK in last_reply or _ASK_MARK in last_reply or ASK_CALC in last_reply)
    if not dropped and "kinds" in memory and (m := _NOT_THAT.search(text)) and _only_slots(text[m.end():]) and (memory.get("banks") or find_banks(text[m.end():], short=True)):
        dropped, text = memory.get("banks") or [], text[m.end():].strip()
    if dropped and ASK_CALC in last_reply and memory.get("pending") and not re.search(r"\w", text):      # 어느 은행 예금인지 물었는데 '하나은행 말고'라고만 했다
        return {"say": ASK_CALC, "pending": memory["pending"]}
    if ASK_CALC in last_reply and memory.get("pending") and (_only_slots(text) or not re.search(r"[?？]|알려", text)) \
            and not (_RATE.search(text) and not re.search(r"기본금리|\d\s?%", text)):
        named = find_banks(text, short=True)
        if named == [HANA]:
            return {"resume": f"{'' if find_banks(text) else HANA + ' '}{text.strip()} {memory['pending']}"}
        if len(named) == 1:
            return {"calc": named[0], "fresh": True, "texts": [memory["pending"], text]}
        if named:
            return {"say": ASK_CALC, "pending": memory["pending"]}
    if bank_calc.continues(text, last_reply, memory, today or date.today()) and find_banks(text, short=True) in ([], [memory["calc"]["bank"]]):
        return {"calc": memory["calc"]["bank"], "texts": [text]}
    if ASK_CALC in last_reply and memory.get("pending") and _typo(said) and not find_banks(text, short=True) and not _only_slots(text):
        return {"say": UNREAD + ASK_CALC, "pending": memory["pending"], "unread": True}
    # 금리 얘기 중이면 (사이에 거절이나 다른 답이 끼었어도) 은행만 말한 '국민' · '국민은?' · '하나 말고'는 금리를 이어 묻는 말이다. 다른 은행 얘기로 넘어가면 memory에 kinds가 없다
    talk = "kinds" in memory and _only_slots(text) and bool(dropped or find_banks(text, short=True))
    waiting = talk and not (memory.get("banks") or memory.get("compare"))
    asked = _ASK_MARK in last_reply or waiting
    whole, tail = said, re.split(r"말고|대신", text)[-1]
    if not dropped and re.search(r"\w", tail):                                # '예금 말고 점심 추천해줘'는 뒤쪽이 묻는 말이다
        text = tail
    banks, kinds, term = find_banks(text, short=asked or talk), find_kinds(text) or (find_kinds(said) if dropped else []), find_term(text)
    compare = bool(_COMPARE.search(text) or ((asked or NOTE_MARK in last_reply) and _ANY_BANK.search(text)) or (dropped and not banks))      # '하나은행 말고'는 나머지 은행을 비교해 보여 준다
    if _OTHER_FIRMS.search(text) and (_RATE.search(text) or asked or "kinds" in memory and _only_slots(_OTHER_FIRMS.sub(" ", text))):
        return {"say": OTHER_FIRM}
    # 새 금리 질문이거나, 되물음에 대한 답 · 금리 안내 뒤의 짧은 이어 묻기('국민은행은요?' · '6개월은?')
    blocked = _NOT_RATE.search(text) or (_ASKS_MEANING.search(text) and not (banks or kinds))
    other = bool([b for b in banks if b != HANA] or "savings" in kinds)      # 하나은행 예금의 이자는 계산 도구가 맡는다
    fresh = not blocked and not _TRANSFER.search(text) and bool(_RATE.search(text) or (other and "이자" in text and not re.search(r"계산|어떻게", text)) or _wants_product(text, banks, kinds))
    if fresh and "우대" in text and not (banks or kinds or asked or NOTE_MARK in last_reply):      # '우대금리 받으려면 어떻게 해요?'는 하나의 정기예금 질문이다
        fresh = False
    follow = _only_slots(text) and ((asked and (banks or compare or kinds or term)) or ((NOTE_MARK in last_reply or talk) and (banks or kinds or term or compare or "우대" in text or "조건" in text) and not (fresh and banks and kinds)))
    if not (fresh or follow):
        if _ASK_MARK in last_reply and memory.get("kinds") and _typo(said) and not banks:
            return {"banks": [], "kinds": memory["kinds"], "term": memory.get("term"), "compare": False, "ask": True, "unread": True}
        return _not_ready(whole, banks if dropped else find_banks(whole), memory)
    # 앞에서 말한 은행은 이어 쓴다. 새로 말한 값이 먼저다. 하나은행 예금 얘기를 하다가 적금을 물으면 이어 쓰지 않고 은행을 묻는다
    new = bool(kinds) and not (banks or compare or asked) and bool(_NEW_ASK.search(text))
    if new:
        return {"banks": [], "kinds": kinds, "term": term, "compare": False, "ask": True}
    if follow or (not (banks or compare) and not ("savings" in kinds and "savings" not in (memory.get("kinds") or []))):
        banks = banks or ([] if compare else memory.get("banks") or [])
        compare = compare or (not banks and bool(memory.get("compare")))
    without = [] if banks or not compare else [*dict.fromkeys([*(memory.get("without") or [] if follow else []), *dropped])] if dropped else (memory.get("without") or [] if follow and not _COMPARE.search(text) else [])
    if follow:
        kinds, term = kinds or memory.get("kinds") or [], term or memory.get("term")
    elif asked:                                               # 한 메시지에서 예금과 적금 금리를 나눠 물어 되묻기가 이어진 경우
        kinds = sorted({*kinds, *(memory.get("kinds") or [])})
    return {"banks": banks, "kinds": kinds, "term": term, "compare": compare, "ask": not (banks or compare), **({"without": without} if without else {})}


def _not_ready(text: str, banks: list[str], memory: dict) -> dict | None:
    """다른 은행이나 적금의 해지 이자 · 약관 질문에 하나은행 약관으로 답하지 않게 막는다. "web": 웹 검색이 켜져 있으면 대신 찾아볼 은행 (app/web_answer.py)."""
    if HANA in banks or not _TERMS_TOPIC.search(text) or _TRANSFER.search(text) or (re.search(r"대출|카드|청약|펀드|보험(?!공사)", text) and not find_kinds(text)):
        return None
    ending = _TERMINATE.search(text) and not _NOT_CALC.search(text)
    if len(banks) == 1 and ending and (calc_intent(text) or re.search(r"계산", text)):
        return {"calc": banks[0], "fresh": True, "texts": [text]}
    if len(banks) == 1 and ending and re.search(r"이자|이율|금리|얼마|손해|어떻게", text):
        return {"say": bank_calc.describe(banks[0]), "banks": banks, "start": bank_calc.start(banks[0]), **({} if bank_calc.bi.table_for(banks[0], None) else {"web": banks})}
    if banks and ending and re.search(r"이자|이율|금리|얼마", text):
        return {"say": ONE_BANK.format(banks=" · ".join(banks), first=banks[0])}
    if banks:
        return {"say": NOT_READY.format(what=" · ".join(banks) + "의 약관과 자세한 상품 조건은"), "banks": banks, "web": banks}
    if "적금" in text and "예금" not in text:
        return {"say": NOT_READY.format(what="적금의 중도해지 이자와 약관은"), "web": []}
    known = memory.get("banks") or []
    if known and HANA not in known and calc_intent(text):
        if len(known) == 1 and not _NOT_CALC.search(text):
            return {"calc": known[0], "fresh": True, "texts": [text]}
        return {"say": NOT_READY.format(what=" · ".join(known) + "의 약관과 자세한 상품 조건은") + " 하나은행 예금이면 '하나은행'을 넣어 다시 물어봐 주세요.", "web": known}
    if not known and calc_intent(text):
        return {"say": ASK_CALC, "pending": text}
    return None


def fetch(kind: str) -> list[dict]:
    """은행의 상품 목록. 상품마다 options(기간별 금리)를 붙인다. 실패하면 예외."""
    products: dict = {}
    options: list = []
    page = pages = 1
    while page <= pages:
        query = urllib.parse.urlencode({"auth": os.environ["FINLIFE_API_KEY"], "topFinGrpNo": "020000", "pageNo": page})
        with urllib.request.urlopen(URL.format(service=KINDS[kind][1]) + "?" + query, timeout=TIMEOUT) as res:
            result = json.load(res)["result"]
        if result.get("err_cd") != "000":
            raise RuntimeError(f"금융감독원 API 오류 {result.get('err_cd')}")
        products.update({(p["fin_co_no"], p["fin_prdt_cd"]): {**p, "options": []} for p in result.get("baseList") or []})
        options += result.get("optionList") or []
        pages = min(int(result.get("max_page_no") or 1), 10)
        page += 1
    for o in options:
        if (o["fin_co_no"], o["fin_prdt_cd"]) in products and o.get("intr_rate") is not None:
            products[o["fin_co_no"], o["fin_prdt_cd"]]["options"].append({**o, "months": int(o["save_trm"])})
    return [p for p in products.values() if p["options"]]


def _top(option: dict) -> float:
    return max(option["intr_rate"], option.get("intr_rate2") or 0)


def _rate(o: dict) -> str:
    how = " · ".join(x for x in (o.get("rsrv_type_nm"), "복리" if o.get("intr_rate_type") == "M" else "") if x)
    best = f"(최고 {_top(o):.2f}%)" if _top(o) > o["intr_rate"] else ""
    return f"{o['intr_rate']:.2f}%{best}" + (f" [{how}]" if how else "")


def _by_term(options: list[dict]) -> str:
    return ", ".join(f"{o['months']}개월 {_rate(o)}" for o in sorted(options, key=lambda o: (o["months"], o.get("rsrv_type_nm") or "")))


def _limits(product: dict) -> str:
    return " (가입 대상 제한 있음)" if str(product.get("join_deny")) in ("2", "3") else ""


def _one_bank(bank: str, products: list[dict], label: str, term: int | None, conditions: bool) -> list[str]:
    mine = [p for p in products if BANKS[bank][0].search(p["kor_co_nm"])]
    if not mine:
        return [f"**{bank} {label}**", "공시 자료에서 상품을 찾지 못했어요."]
    rows = [(p, [o for o in p["options"] if term in (None, o["months"])]) for p in mine]
    rows = sorted((r for r in rows if r[1]), key=lambda r: -max(map(_top, r[1])))
    if not rows:
        months = sorted({o["months"] for p in mine for o in p["options"]})
        return [f"**{bank} {label}**", f"{term}개월 상품은 공시되어 있지 않아요. 있는 기간: {', '.join(f'{m}개월' for m in months)}"]
    out = [f"**{bank} {label}**"]
    for p, options in rows[:MAX_ROWS]:
        out.append(f"- {' '.join(p['fin_prdt_nm'].split())}{_limits(p)}: {_by_term(options)}")
        if conditions and p.get("spcl_cnd"):
            out.append("우대 조건: " + " ".join(p["spcl_cnd"].split()))
    return out + ([f"- 그 밖에 {len(rows) - MAX_ROWS}개 상품이 더 있어요."] if len(rows) > MAX_ROWS else [])


def _comparison(products: list[dict], label: str, term: int, banks: list[str], without: list[str]) -> list[str]:
    best: dict = {}
    for p in products:
        if banks and not any(BANKS[b][0].search(p["kor_co_nm"]) for b in banks) or any(BANKS[b][0].search(p["kor_co_nm"]) for b in without):
            continue
        for o in p["options"]:
            if o["months"] == term and (p["fin_co_no"] not in best or _top(o) > _top(best[p["fin_co_no"]][1])):
                best[p["fin_co_no"]] = (p, o)
    rows = sorted(best.values(), key=lambda r: -_top(r[1]))
    out = [f"**{' · '.join(without) + ' 말고 다른 ' if without else ''}은행별 {label} 비교 ({term}개월, 은행마다 최고 금리가 가장 높은 상품 하나)**"]
    names = {name: pattern for name, (pattern, _) in BANKS.items()}
    for p, o in rows[:MAX_ROWS]:
        bank = next((n for n, pattern in names.items() if pattern.search(p["kor_co_nm"])), p["kor_co_nm"])
        out.append(f"- {bank} {' '.join(p['fin_prdt_nm'].split())}{_limits(p)}: {_rate(o)}")
    if len(rows) > MAX_ROWS:
        out.append(f"- 최고 금리가 높은 {MAX_ROWS}곳만 보여 드려요. 나머지 {len(rows) - MAX_ROWS}곳은 은행 이름으로 물어봐 주세요.")
    missing = [b for b in banks if not any(BANKS[b][0].search(p["kor_co_nm"]) for p, _ in rows)]
    if missing:
        out.append(f"- {' · '.join(missing)}: {term}개월 상품을 찾지 못했어요.")
    return out if len(out) > 1 else [*out, "공시된 상품을 찾지 못했어요."]


def answer(text: str, wanted: dict) -> dict:
    """{"answer": 화면에 보낼 답, "saved": 기록에 남길 글, "status"}"""
    if "say" in wanted:
        return {"answer": wanted["say"], "saved": wanted["say"], "status": "missing_bank" if "pending" in wanted else "not_ready"}
    kinds = wanted["kinds"] or list(KINDS)
    label = " · ".join(KINDS[k][0] for k in kinds)
    if wanted["ask"]:
        ask = (UNREAD if wanted.get("unread") else "") + ASK.format(kind=label)
        return {"answer": ask, "saved": ask, "status": "missing_bank"}
    progress.report("bank_rates")
    many = wanted["compare"] or len(wanted["banks"]) > 1
    blocks, month = [], ""
    try:
        for kind in kinds:
            products = fetch(kind)
            month = max([month, *(str(p.get("dcls_month") or "") for p in products)])
            lines = (_comparison(products, KINDS[kind][0], wanted["term"] or COMPARE_TERM, wanted["banks"], wanted.get("without") or []) if many
                     else _one_bank(wanted["banks"][0], products, KINDS[kind][0], wanted["term"], "우대" in text or "조건" in text))
            blocks.append("\n".join(lines))
    except Exception:                                         # 연결 실패 · 키 오류 · 형식 변경. 예외 글에는 키가 든 주소가 있을 수 있어 남기지 않는다
        return {"answer": FAIL, "saved": FAIL, "status": "error"}
    published = f" ({month[:4]}년 {int(month[4:6])}월 공시)" if re.fullmatch(r"\d{6}", month) else ""
    who = " · ".join(wanted["banks"]) or "여러 은행"
    return {"answer": "\n\n".join([*blocks, SOURCE.format(month=published)]), "saved": f"({who}의 {label} {NOTE_MARK}", "status": "ok"}
