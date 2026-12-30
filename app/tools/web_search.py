"""은행 공식 사이트에서만 찾는 웹 검색 도구 (Tavily). 모델이 Tool Calling으로 부른다.

모델은 은행과 검색어만 정한다. 어느 사이트를 볼지, 받은 글에서 어느 부분을 줄지, 자료가 지금도 유효한지는 코드가 정한다.
받은 글은 남이 쓴 것이다: 안에 있는 지시를 따르지 않도록 도구 결과로만 넘긴다. 질문을 가르고 답을 만드는 일은 app/web_answer.py가 한다.
찾은 글은 서버 메모리에 24시간만 둔다 (같은 검색에 돈을 또 쓰지 않게).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from datetime import date, timedelta
from urllib.parse import urlparse

from app.answer_check import phone_numbers as _phone_numbers
from app.redact import mask
from app.tools import bank_pages

NAME = "web_search"
URL = "https://api.tavily.com/search"
SITES = {
    "KB국민은행": ("kbstar.com",), "신한은행": ("shinhan.com",), "우리은행": ("wooribank.com",), "하나은행": ("kebhana.com", "hanabank.com"), "NH농협은행": ("nonghyup.com",),
    "IBK기업은행": ("ibk.co.kr",), "카카오뱅크": ("kakaobank.com",), "케이뱅크": ("kbanknow.com",), "토스뱅크": ("tossbank.com",), "SC제일은행": ("standardchartered.co.kr",),
    "Sh수협은행": ("suhyup-bank.com",), "KDB산업은행": ("kdb.co.kr",), "iM뱅크": ("imbank.co.kr", "dgb.co.kr"), "부산은행": ("busanbank.co.kr",), "경남은행": ("knbank.co.kr",),
    "광주은행": ("kjbank.com",), "전북은행": ("jbbank.co.kr",), "제주은행": ("jejubank.co.kr",)}
LIMIT, WIDTH = 3, 800                                  # 한 번에 모델에 주는 자료 수와 자료마다의 글자 수 (Qwen4의 컨텍스트 8,192토큰 안에서 세 번 찾을 수 있게)
LISTED_WIDTH = 1200                                    # 확인해 둔 페이지는 많아야 두 개라 더 길게 준다
SPEC = {"type": "function", "function": {
    "name": NAME,
    "description": "은행 공식 홈페이지에서 예금 · 대출 · 카드의 조건과 약관을 찾는다. 은행 한 곳씩 찾는다. 결과가 질문과 맞지 않으면 검색어를 바꿔 다시 부른다.",
    "parameters": {"type": "object", "required": ["bank", "query"], "properties": {
        "bank": {"type": "string", "enum": list(SITES), "description": "찾을 은행"},
        "query": {"type": "string", "description": "고객이 물은 상품 종류와 알고 싶은 조건을 낱말로 적는다. 고객이 말한 상품 종류를 다른 상품으로 바꾸지 않는다. 고객의 이름 · 계좌번호 · 금액은 넣지 않는다."}}}}}

_DATE = r"(20\d{2})\s?[.\-/년]\s?(\d{1,2})\s?[.\-/월]\s?(\d{1,2})\s?[.일]?"
_PERIOD = re.compile(r"(?:심의필?|유효\s?기간)[^~∼～]{0,60}?" + _DATE + r"\s?[~∼～]\s?" + _DATE)
_AS_OF = re.compile(_DATE + r"[^\S\n]?(?:\([월화수목금토일]\))?\s?(?:기준|현재|시행)|(?:기준일|시행일|심의일|작성일|개정일)[^\d\n]{0,8}" + _DATE)


_NUMBER = re.compile(r"\d\s?%|(?<![\d.])\d\.\d{1,2}(?![\d.])|\d\s?회|\d/10|\d개월|\d분의|[×Xx]\s?\d|\|\s?\d")
_CLOCK = re.compile(r"\d{1,2}\s?:\s?\d{2}|24\s?시간")
_DEPOSIT_CLOSE = re.compile(r"(?<!외화)(?:예금|적금|부금)(?:(?!펀드|보험|증권|대출|외화|카드|담보|신탁).){0,60}?해지(?!\s?\(외화)|해지\s?(?:예금|적금)")
_LOAN = re.compile(r"(?:예금|적금|부금|수신)\s?담보\s?대출|담보\s?제공|대출\s?한도")
_PARTIAL = re.compile(r"(?:일부|분할|부분)\s?(?:해지|인출|출금|지급)|긴급\s?출금|중도\s?인출")
_RENEW = re.compile(r"재예치|자동\s?(?:재예치|연장)")      # 몇 번까지 되는지가 바로 옆에 적힌다
_TIMES = re.compile(r"\d+\s?(?:회|번|차례)|횟수")
_TOPICS = (_LOAN, _PARTIAL, re.compile(r"중도\s?해지\s?(?:이율|이자율|금리|이자)?"), re.compile(r"만기\s?(?:일\s?)?(?:후|이후|경과)"), _RENEW)
_OTHERS = (("외화예금", r"외화|달러|엔화|유로", r"외화|예치\s?통화|\bUSD\b"),
           ("퇴직연금 · ISA용 예금", r"퇴직연금|ISA|IRP|디폴트", r"퇴직연금|디폴트옵션|연금사업자|신탁보수|\bIRP\b|ISA\s?계좌"),
           ("지역 농 · 축협 상품 (은행이 아님)", r"지역\s?농협|축협|조합|예탁금", r"예탁금|조합원"))
HEAD = 120                                             # 어느 상품의 글인지 모델이 알 수 있게 함께 주는 첫머리의 글자 수
_MENU = re.compile(r"[<>{}]|&lt;|바로가기|로그인|메뉴|전체서비스|은행소개|인증센터")
OLD_YEARS = 3                                          # 기준일이 이보다 오래됐으면 더 새 자료를 먼저 주고, 기준일이 오래됐다고 알린다


def _day(parts) -> date | None:
    try:
        return date(*map(int, parts))
    except ValueError:
        return None


def judge_date(text: str, today: date) -> dict:
    """자료에 적힌 날짜로 지금도 쓸 수 있는지 판정한다. 유효기간이 모두 지났으면 expired, 유효기간 안이면 valid, 기준일만 있으면 dated, 날짜가 없으면 unknown."""
    periods = [(_day(m.groups()[:3]), _day(m.groups()[3:])) for m in _PERIOD.finditer(text)]
    periods = [(a, b) for a, b in periods if a and b]
    if periods:
        start, end = max(periods, key=lambda p: p[1])
        return {"status": "expired" if end < today else "valid", "date": f"유효기간 {start}~{end}"}
    days = [_day([g for g in m.groups() if g]) for m in _AS_OF.finditer(text)]
    days = [d for d in days if d and d <= today]
    return {"status": "dated", "date": f"{max(days)} 기준"} if days else {"status": "unknown", "date": None}


def answers(part: str, topic: re.Pattern) -> int:
    """이 부분에 주제에 대한 숫자가 얼마나 있나. 이율표는 주제 낱말 뒤 전부, 한도나 횟수는 그 낱말 가까이만 본다 (메뉴에 이름만 있는 부분을 고르지 않게)."""
    if topic in (_LOAN, _PARTIAL, _RENEW):
        number = _TIMES if topic is _RENEW else _NUMBER
        return max((len(number.findall(part[m.start():m.end() + 150])) for m in topic.finditer(part)), default=0)
    at = topic.search(part)                            # 표 제목만 걸리고 숫자는 잘리지 않게, 주제 낱말 뒤에 나오는 숫자를 센다
    return len(_NUMBER.findall(part[at.start():])) if at else 0


def passage(texts: list[str], query: str, width: int = WIDTH) -> str:
    """글들에서 검색어가 가장 많이 나오는 부분 하나. 받은 전체 글(raw_content)은 앞부분만 올 때가 있어 요약 글(content)도 함께 본다."""
    texts = [re.sub(r"\s+", " ", t).strip() for t in texts if t]
    words = {w for w in re.findall(r"[가-힣A-Za-z]{2,}", query)}
    topic, hours, act = topic_of(query), bank_pages.about_hours(query), re.search(r"담보\s?대출|해지|가입|이체|대출", query)

    # 물은 일이 적힌 줄. 해지는 펀드나 외화가 아니라 원화 예금의 것이어야 한다
    row = _DEPOSIT_CLOSE if act and act[0] == "해지" else re.compile(re.escape(act[0])) if act else None

    def score(part):
        if hours:                                      # 메뉴에도 '예금 · 해지'가 있어 시각이 많은 곳을 고른다
            return len(_CLOCK.findall(part)) + 40 * bool(row and any(_CLOCK.search(part[m.start():m.end() + 25]) for m in row.finditer(part))) + sum(w in part for w in words)
        return sum(w in part for w in words) * 3 + (answers(part, topic) if topic else len(_NUMBER.findall(part)))
    if not texts:
        return ""
    if topic in (_LOAN, _PARTIAL, _RENEW):                     # 한도나 횟수가 바로 뒤에 나오는 자리를 가운데 둔다 (끝에서 잘리지 않게)
        number = _TIMES if topic is _RENEW else _NUMBER      # 금리가 많은 자리가 아니라 횟수가 적힌 자리
        spots = [(len(number.findall(t[m.start():m.end() + 150])), sum(w in t[max(0, m.start() - 200):m.end() + width - 200] for w in words), -m.start(), t) for t in texts for m in topic.finditer(t)]
        if spots:
            _, _, at, text = max(spots, key=lambda c: c[:3])
            start = max(0, -at - 200)
            return ("…" if start else "") + text[start:start + width] + ("…" if start + width < len(text) else "")
    text, start = max(((t, i) for t in texts for i in range(0, max(len(t) - width, 0) + 100, 100)), key=lambda c: score(c[0][c[1]:c[1] + width]))
    return ("…" if start else "") + text[start:start + width] + ("…" if start + width < len(text) else "")


def topic_of(query: str) -> re.Pattern | None:
    return next((p for p in _TOPICS if p.search(query)), None)


def other_product(title: str, part: str, query: str) -> str | None:
    """질문한 상품이 아닌 자료면 무엇인지. 질문에 그 말이 있으면(외화예금을 물으면 외화 자료) 해당하지 않는다."""
    text = f"{title} {part}"
    for name, asked, sign in _OTHERS:
        if not re.search(asked, query) and re.search(sign, text):
            return name
    if "예금" in query and not re.search(r"적금|부금", query) and len(re.findall(r"적금|부금|적립식|월\s?납입|정액식", text)) > len(re.findall(r"정기예금|거치식|예금상품|실세예금", text)):
        return "적금"
    if re.search(r"판매\s?(?:종료|중지|중단)", title):
        return "판매가 끝난 상품"
    return None


def is_old(when: dict, today: date) -> bool:
    """기준일이 오래됐나. 은행이 그 뒤로 바꾸지 않았으면 여전히 최신이므로 버리지 않는다: 답이 있는 더 새 자료를 먼저 주고, 오래된 것은 기준일을 밝히게 한다."""
    return when["status"] == "dated" and today - date.fromisoformat(when["date"][:10]) > timedelta(days=365 * OLD_YEARS)


def freshness(url: str, whole: str, part: str, today: date) -> dict:
    """문서 파일은 적힌 유효기간을 그대로 믿는다. 웹 페이지에는 쿠폰 안내 같은 다른 글의 유효기간이 섞여 있어, 답에 쓸 부분에 적힌 것이 아니면 모른다고 밝힌다."""
    when = judge_date(whole, today)
    if when["status"] == "expired" and not re.search(r"\.pdf|download", url, re.I) and judge_date(part, today)["status"] != "expired":
        return {"status": "unknown", "date": f"확인 못 함 (페이지 안에 지난 {when['date']} 문구가 있음)"}
    return when


def fetch(bank: str, query: str) -> list[dict]:
    body = {"query": f"{bank} {query}", "include_domains": list(SITES[bank]), "max_results": 6, "include_raw_content": "text"}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response).get("results") or []


CACHE_SECONDS = 24 * 3600
_cache: dict = {}                                      # (은행, 검색어): (받은 때, 결과)


class NotAllowed(Exception):
    """오늘 또는 이 질문의 검색 횟수를 다 썼다."""


def _find(bank: str, query: str, allow) -> list[dict]:
    """전에 받은 결과가 있으면 그것을, 없으면 allow()에 물어보고 찾는다."""
    now, key = time.time(), (bank, query)
    for old in [k for k, (at, _) in list(_cache.items()) if now - at > CACHE_SECONDS]:
        _cache.pop(old, None)
    kept = _cache.get(key)
    if kept:
        return kept[1]
    if not allow():
        raise NotAllowed
    found = fetch(bank, query)
    if found:
        _cache[key] = (now, found)
    return found


def official(url: str, bank: str) -> bool:
    parts = urlparse(url)
    host = (parts.hostname or "").lower()
    return parts.scheme in ("http", "https") and any(host == site or host.endswith("." + site) for site in SITES[bank])


def web_search(bank: str, query: str, today: date | None = None, allow=lambda: True, given: list[dict] = (), joined: date | None = None, joining: bool = False) -> dict:
    """모델에 줄 결과. 공식 사이트가 아닌 자료는 뺀다. allow: 돈이 드는 검색을 하기 직전에 부른다. False면 찾지 않는다.
    given: 이 질문에 이미 준 자료. 목록의 페이지를 이미 줬으면 다시 주지 않고 웹에서 찾고, 같은 글은 새 자료 뒤에 둔다.
    유효기간이 끝난 설명서는 전에 가입한 사람에게 맞을 수 있어, 유효한 자료에 답이 없을 때만 끝난 날을 밝히고 준다 (사용자 결정 2026-12-30).
    joined: 가입한 날. 그날이 유효기간 안인 설명서를 먼저 준다. joining: 새로 가입하려는 질문. 끝난 설명서를 주지 않는다."""
    if bank not in SITES or not isinstance(query, str) or not query.strip():
        return {"status": "invalid_input", "message": f"bank는 다음 중 하나여야 한다: {', '.join(SITES)}. query에는 찾을 내용을 적는다."}
    today, seen = today or date.today(), {}
    # shortcut: 상품 이름을 말해도 목록의 대표 상품을 먼저 준다. 그 상품이 목록에 없어서 틀리는 일이 보이면 상품 이름으로 가른다
    known = {x["url"] for x in given}
    _sort(bank_pages.read_all([u for u in bank_pages.urls_for(bank, query) if u not in known]), bank, query, today, seen, listed=True)
    seen = {url: x for url, x in seen.items() if x["fits"]}
    if any(_current(x, joined) for x in seen.values()):                                           # 확인해 둔 페이지에 답이 있으면 검색하지 않는다
        return _result(bank, seen, given, joined, joining)
    try:
        found = _find(bank, mask(query.strip())[:200], allow)
    except Exception as e:                             # 끊김 · 한도 초과 · 잘못된 키: 자세한 내용은 답에 싣지 않는다
        kept = _result(bank, seen, given, joined, joining)
        if kept["results"]:                            # 목록의 끝난 설명서라도 있으면 그것을 준다
            return kept
        if not isinstance(e, NotAllowed):
            return {"status": "error", "message": "지금은 웹에서 찾을 수 없다. 은행 홈페이지나 고객센터에서 확인하도록 안내한다.", "reason": type(e).__name__ + (f" {e.code}" if hasattr(e, "code") else "")}
        return {"status": "limit", "message": "더 찾을 수 없다. 지금까지 찾은 자료로 답한다."}
    _sort(found, bank, query, today, seen)
    if not any(x["fits"] and _current(x, joined) for x in seen.values()):      # 질문한 상품의 자료가 없으면 검색어를 바꿔 한 번만 더 찾는다 (크레딧 1 더 씀)
        try:
            _sort(_find(bank, f"{'원화 ' if '예금' in query and '외화' not in query else ''}{mask(query.strip())[:180]} 상품설명서", allow), bank, query, today, seen)
        except Exception:                              # 두 번째 검색이 안 되면 처음 찾은 것만 쓴다
            pass
    out = _result(bank, seen, given, joined, joining)
    if given:                                          # 처음 준 자료에 답이 없어 다시 찾는 중이면 예금 약관과 다른 상품의 페이지도 함께 준다
        terms = {}
        _sort(bank_pages.read_all([u for u in bank_pages.more_for(bank, query) if u not in known][:2]), bank, query, today, terms, listed=True)
        extra = _result(bank, terms, given, joined, joining)
        if extra["results"]:
            out = {**out, "status": "ok", "results": [*out["results"], *extra["results"]]}
    return out


def _in_force(x: dict, day: date | None) -> bool:
    return bool(day and x["period"] and x["period"][0] <= day <= x["period"][1])


def _current(x: dict, joined: date | None) -> bool:
    return not x["expired"] or _in_force(x, joined)


def _result(bank: str, seen: dict, given: list[dict] = (), joined: date | None = None, joining: bool = False) -> dict:
    enough = not given and any(x["fits"] and _current(x, joined) for x in seen.values())
    kept = [x for x in seen.values() if _current(x, joined) or not (joining or enough)]
    dropped = len(seen) - len(kept)
    shown = {(x["url"], x["text"]) for x in given}
    ranked = sorted(kept, key=lambda x: ((x["url"], x["text"]) in shown, not x["fits"], x["other"] is not None, not _in_force(x, joined), x["expired"], x["old"]))
    usable = [x for x in ranked if x["other"] is None]
    chosen = (usable or ranked)[:LIMIT]
    out = {"status": "ok" if chosen else "not_found", "bank": bank, "results": [
        {"title": x["title"], "url": x["url"], "date": x["date"], "text": x["text"], **({"ended": x["period"][1].isoformat()} if x["expired"] else {}), **({"주의": f"질문한 상품이 아니다: {x['other']}"} if x["other"] else {"주의": f"유효기간이 {x['period'][1]}에 끝난 설명서다. 그 전에 가입한 사람의 조건으로만 말하고 지금 조건이라고 하지 않는다."} if x["expired"] else {"주의": "기준일이 오래됐다. 쓰면 언제 기준인지와 지금은 다를 수 있다는 것을 밝힌다."} if x["old"] else {})} for x in chosen]}
    notes = []
    if chosen and not usable:
        notes.append("질문한 상품의 자료는 찾지 못했다. 아래 숫자를 질문한 상품의 것처럼 말하지 않는다.")
    if dropped:
        notes.append(f"유효기간이 끝난 자료 {dropped}개는 뺐다.")
    if notes:
        out["note"] = " ".join(notes)
    return out


def _sort(found: list[dict], bank: str, query: str, today: date, seen: dict, listed: bool = False) -> None:
    """받은 자료를 고를 수 있게 정리해 seen에 더한다."""
    topic = topic_of(query)
    for item in found:
        item = {**item, "title": item.get("title") or "", "url": item.get("url") or ""}       # 비어 있거나 빠진 값이 올 수 있다
        texts = [t for t in (item.get("raw_content"), item.get("content")) if t]
        if not texts or item["url"] in seen or not official(item["url"], bank):
            continue
        current = [t.split("상품내용 변경에 관한 사항")[0] or t for t in texts]       # 하나은행: 뒤에 붙은 '변경 전 · 변경 후' 이력에서 옛 이율을 읽지 않게
        part = passage(current, query, LISTED_WIDTH if listed else WIDTH)
        when = freshness(item["url"], "\n".join(texts), part, today)
        period = tuple(date.fromisoformat(d) for d in when["date"].removeprefix("유효기간 ").split("~")) if when["status"] in ("valid", "expired") else None
        whole = " ".join([item["title"], *texts])
        other = None if listed else other_product(item["title"], part, query)     # 목록의 페이지는 어떤 상품인지 이미 확인했다
        if not listed and other is None and "정기예금" in query and not re.search(r"적금|부금|대출", query) and "적금" in whole and not re.search(r"정기예금|거치식|예금상품|실세예금", whole):
            other = "적금"                             # 쓸 부분에는 상품 이름이 없을 때가 있다 (제목이 "상품안내"인 적금 페이지)
        head = re.sub(r"\s+", " ", texts[0]).strip()[:HEAD]
        if part.startswith(head[:40]) or _MENU.search(head):
            head = ""                                  # 이미 들어 있거나 홈페이지 메뉴뿐이면 주지 않는다
        fits = other is None and (item.get("sure") or not topic or answers(part, topic) >= (1 if topic in (_LOAN, _PARTIAL, _RENEW) else 2))
        seen[item["url"]] = {"title": item["title"][:80], "url": item["url"], "date": when["date"] or "날짜가 적혀 있지 않음", "text": f"(글 첫머리: {head}) {part}" if head else part, "other": other, "old": is_old(when, today), "fits": fits, "expired": when["status"] == "expired", "period": period}


_PRODUCT = re.compile(r"「([^」]{2,30})」|([가-힣A-Za-z0-9\-_]{2,}(?:예금|적금|부금)[ⅠⅡⅢⅣⅤ]?)(?![가-힣])")
_GENERIC = re.compile(r"^(?:정기|거치식|적립식|자유|자유적립식|휴면|보통|외화|목돈마련|상품|퇴직연금)+(?:정기)?(?:예금|적금|부금)$")


def product_of(source: dict) -> str | None:
    """이 자료가 어느 상품의 것인지. 확인해 둔 페이지는 적어 둔 이름, 그 밖에는 제목이나 글 첫머리에 한 낱말로 적힌 이름. 확실하지 않으면 None."""
    if source["url"] in bank_pages.NAMES:
        return bank_pages.NAMES[source["url"]]
    for text in (source["title"], source["text"][:HEAD + 100]):
        for m in _PRODUCT.finditer(text.replace("\\", "")):
            name = (m.group(1) or m.group(2)).strip()
            if re.search(r"예금|적금|부금", name) and not _GENERIC.search(name):
                return name
    return None


def ended_line(sources: list[dict]) -> str:
    """유효기간이 끝난 설명서를 쓴 답 뒤에 코드가 붙이는 말."""
    lines = []
    for s in sources:
        if s.get("ended"):
            day = date.fromisoformat(s["ended"])
            lines.append(f"※ {product_of(s) or '찾은 상품'} 설명서의 유효기간은 {day.year}년 {day.month}월 {day.day}일에 끝났어요. 그 전에 가입하셨다면 이 조건이 맞을 수 있지만, 새로 가입하신다면 달라졌을 수 있어요. 은행에서 확인해 주세요.")
    return "\n\n" + "\n".join(dict.fromkeys(lines)) if lines else ""


def products_line(sources: list[dict]) -> str:
    """답 맨 앞에 코드가 붙이는 말. 한 상품의 조건을 은행 전체의 기준으로 읽지 않게 한다."""
    names = list(dict.fromkeys(n for n in map(product_of, sources) if n))
    if not sources:
        return ""
    return (f"찾아본 상품 자료: {', '.join(names)}. " if names else "") + "상품마다 조건이 다를 수 있어요.\n\n"


_NOT_FOUND = re.compile(r"(?:찾지|확인하지|확인되지)\s?(?:는\s)?(?:못|않)|찾을 수 없|확인할 수 없|안내드릴 수 없|확인이 어렵|(?:나와|적혀|명시돼|명시되어|안내돼|안내되어|기재돼|기재되어)\s?있지\s?않|단정(?:할\s?수\s?없|하기\s?어렵)|확답(?:하기)?\s?어렵")


def not_found(answer: str) -> bool:
    return bool(_NOT_FOUND.search(answer))


def where_to_look(answer: str, bank: str | None, query: str) -> str:
    """답을 찾지 못했다는 답 뒤에 붙일 공식 주소. 찾았으면 빈 글."""
    url = bank_pages.guide(bank, query) if bank and (not answer.strip() or not_found(answer)) else None
    return f"\n\n직접 확인할 곳: {bank} 공식 페이지 {url}" if url else ""


_PHONE = re.compile(r"(?<![\d-])(?:0\d{1,2}[-.\s)]{1,2}\d{3,4}[-.\s]\d{4}|1[568]\d{2}[-.\s]?\d{4}|1[568]\d{2}-[A-Za-z]+)(?![\d-])")


def drop_unknown_phones(answer: str, sources: list[dict]) -> str:
    """자료에 없는 전화번호를 답에서 뺀다. Qwen4는 고객센터 번호를 지어내는 일이 잦다."""
    def digits(s):
        return re.sub(r"^82", "0", re.sub(r"\D", "", s))
    def phones(s):
        return {*_PHONE.findall(s), *_phone_numbers(s)}
    known = {digits(m) for s in sources for m in phones(f"{s['title']} {s['text']}")}
    unknown = sorted((m for m in phones(answer) if re.search("[A-Za-z]", m) or digits(m) not in known), key=len, reverse=True)
    for phone in unknown:
        near = re.escape(phone)
        answer = re.sub(rf"\s?\(\s?[☎📞]?\s?{near}(?:\s?등)?\s?\)|\s?[☎📞]?\s?{near}", "", answer)
    return answer
