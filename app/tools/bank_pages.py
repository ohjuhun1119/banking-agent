"""은행 · 질문 종류별 공식 페이지 주소. 웹 검색 도구가 검색하기 전에 먼저 읽는다 (답이 있는 페이지를 검색이 놓치는 일이 많다).

주소만 적는다. 읽은 글은 서버 메모리에 24시간만 두고, 유효기간은 쓸 때마다 다시 본다. 2026-12-29에 하나씩 열어 답이 글에 있는지 확인했다. robots.txt가 막거나(KB국민은행 · IBK기업은행 문서 파일) robots.txt 읽기를
거부한(SC제일은행 · 광주은행) 곳, 글에 이율이 없는(KDB산업은행 · 부산은행 · 전북은행, IBK기업은행 담보대출) 곳은 넣지 않았다. 그런 곳은 검색으로 찾는다.
"""
from __future__ import annotations

import html
import io
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

AGENT = "Mozilla/5.0 (compatible; bank-terms-reader/0.1)"
TIMEOUT, MAX_BYTES = 10, 6_000_000
DEPOSIT, SAVINGS, LOAN = "예금", "적금", "예금담보대출"
_HANA = "https://www.kebhana.com/cont/mall/mall08/"
_NH = "https://img.nonghyup.com/file/ebank/product/guide/"
_SHINHAN = "https://img.shinhan.com/sbank2016/seol/"
_WOORI = "https://spot.wooribank.com/pot/Dream?withyou="
_IM = "https://www.imbank.co.kr/upload/newbbs/FNM001/"
_KN = "https://m.knbank.co.kr/ib20/mnu/"
_JEJU = "https://www.jejubank.co.kr/hmpg/prdGdnc/sid/mndp.do?mode=detail&prdId=SID_"
PAGES = {
    "신한은행": {DEPOSIT: [_SHINHAN + "20260921000001830001LC000030.PDF", _SHINHAN + "20260114000000090007LC000030.PDF"], SAVINGS: [_SHINHAN + "20240202000000990013LC000030.PDF"], LOAN: [_SHINHAN + "20260921000001830001LC000030.PDF"]},
    "우리은행": {DEPOSIT: [_WOORI + "PODEP0049"], SAVINGS: [_WOORI + "PODEP0049"], LOAN: [_WOORI + "POLON0075"]},
    "하나은행": {DEPOSIT: ["https://m.hanabank.com/cont/product/s_product03/1491100_154106.jsp"], SAVINGS: ["https://m.kebhana.com/cont/product/s_product02/1493146_154033.jsp"], LOAN: [_HANA + "mall0802/mall080202/1420298_115196.jsp"]},
    "NH농협은행": {DEPOSIT: [_NH + "10001160_pi.pdf", _NH + "10000779_pi.pdf"], SAVINGS: [_NH + "10000738_pi.pdf", _NH + "10000961_pi.pdf"], LOAN: [_NH + "10001160_pi.pdf", _NH + "10000738_pi.pdf"]},
    "IBK기업은행": {DEPOSIT: ["https://blog.ibk.co.kr/569739"], SAVINGS: ["https://blog.ibk.co.kr/569719"]},
    "카카오뱅크": {DEPOSIT: ["https://www.kakaobank.com/products/deposit"], SAVINGS: ["https://www.kakaobank.com/products/savings"]},
    "케이뱅크": {DEPOSIT: ["https://www.kbanknow.com/web/product/deposit/codek-fixed"], SAVINGS: ["https://www.kbanknow.com/web/product/deposit/codek-saving"], LOAN: ["https://www.kbanknow.com/ib20/mnu/FPMLON020000"]},
    "토스뱅크": {DEPOSIT: ["https://www.tossbank.com/articles/desired-date-maturity"], SAVINGS: ["https://www.tossbank.com/articles/free-saving-account"]},
    "iM뱅크": {SAVINGS: [_IM + "202506112152328804739597.pdf"], LOAN: [_IM + "202606221010435645102769.pdf"]},
    "경남은행": {DEPOSIT: [_KN + "MBWSFM020101000?FNC_PRD_NO=0000211063&FNC_PRD_DIS_CD=01&historyIgnore=Y"], SAVINGS: [_KN + "MBWSFM030103000?FNC_PRD_NO=0000210389&FNC_PRD_DIS_CD=01&historyIgnore=Y"], LOAN: [_KN + "MBWSFM020101000?FNC_PRD_NO=0000211063&FNC_PRD_DIS_CD=01&historyIgnore=Y"]},
    "제주은행": {DEPOSIT: [_JEJU + "fe60f23f26d04960aaee379e6309f2f0", _JEJU + "2559974f0c9046eda60ddfcf47c054ee"], SAVINGS: [_JEJU + "35b9d491b8fe490fa013163166416904"]},
}

# 제목이나 글만으로 상품 이름을 알기 어려운 페이지
NAMES = {
    PAGES["신한은행"][DEPOSIT][0]: "신한 슈퍼SOL 웰컴 정기예금", PAGES["신한은행"][DEPOSIT][1]: "신한 SOL메이트 정기예금", PAGES["신한은행"][SAVINGS][0]: "신한 청년 처음적금",
    _WOORI + "PODEP0049": "우리은행 정기예금 · 정기적금 공통 이율표", PAGES["하나은행"][DEPOSIT][0]: "하나의 정기예금", PAGES["하나은행"][SAVINGS][0]: "부자씨 적금", PAGES["하나은행"][LOAN][0]: "하나은행 예금담보대출",
    PAGES["우리은행"][LOAN][0]: "우리은행 예금담보대출", PAGES["IBK기업은행"][DEPOSIT][0]: "IBK 월지급식 예금(중금채)", PAGES["카카오뱅크"][DEPOSIT][0]: "카카오뱅크 정기예금", PAGES["카카오뱅크"][SAVINGS][0]: "카카오뱅크 자유적금",
    PAGES["케이뱅크"][DEPOSIT][0]: "코드K 정기예금", PAGES["케이뱅크"][SAVINGS][0]: "코드K 자유적금", PAGES["케이뱅크"][LOAN][0]: "케이뱅크 예금 · 적금 담보대출",
    PAGES["토스뱅크"][DEPOSIT][0]: "토스뱅크 원하는 날 만기되는 정기예금", PAGES["토스뱅크"][SAVINGS][0]: "토스뱅크 자유적금",
}
# 페이지를 읽지는 못하지만(막힘 · 글에 이율이 없음 · 응답 없음) 답을 못 찾았을 때 고객에게 알려 줄 공식 주소. 검색 결과에 나온 주소에서 골랐다 (2026-12-29)
GUIDES = {
    "KB국민은행": {None: "https://obank.kbstar.com"},
    "SC제일은행": {DEPOSIT: "https://www.standardchartered.co.kr/np/kr/pl/et/InterestRateDeposit2P.jsp", LOAN: "https://www.standardchartered.co.kr/np/kr/pl/bw/LoanDetail.jsp?id=137", None: "https://www.standardchartered.co.kr"},
    "Sh수협은행": {DEPOSIT: "https://www.suhyup-bank.com/ib20/mnu/PBM01142", SAVINGS: "https://www.suhyup-bank.com/ib20/mnu/PBM01142", None: "https://www.suhyup-bank.com"},
    "KDB산업은행": {DEPOSIT: "https://banking.kdb.co.kr/bp/BMDEWP01N10.act?_mnuId=IBFMFM0015&PRD_C=100018000101", None: "https://www.kdb.co.kr"},
    "부산은행": {DEPOSIT: "https://www.busanbank.co.kr/ib20/mnu/FPMPDTDT0000001?FPCD=0010100060&KWD=", None: "https://www.busanbank.co.kr"},
    "광주은행": {DEPOSIT: "https://www.kjbank.com/ib20/mnu/FPMDPTR030001", SAVINGS: "https://www.kjbank.com/ib20/mnu/FPMDPTR030001", None: "https://www.kjbank.com"},
    "전북은행": {None: "https://www.jbbank.co.kr"},
    "IBK기업은행": {None: "https://www.ibk.co.kr"}, "신한은행": {None: "https://www.shinhan.com"}, "우리은행": {None: "https://www.wooribank.com"}, "하나은행": {None: "https://www.kebhana.com"},
    "NH농협은행": {None: "https://banking.nonghyup.com"}, "카카오뱅크": {None: "https://www.kakaobank.com"}, "케이뱅크": {None: "https://www.kbanknow.com"}, "토스뱅크": {None: "https://www.tossbank.com"},
    "iM뱅크": {None: "https://www.imbank.co.kr"}, "경남은행": {None: "https://www.knbank.co.kr"}, "제주은행": {None: "https://www.jejubank.co.kr"},
}


_HOURS = re.compile(r"주말|토요일|일요일|공휴일에도|밤에|야간|새벽|24시간|몇\s?시|(?:이용|신청|가능한?|해지|영업|운영)\s?시간")


def about_hours(text: str) -> bool:
    """언제 이용할 수 있는지를 묻나. '만기일이 주말이면'은 이용시간이 아니라 상품 조건이다."""
    return bool(_HOURS.search(re.sub(r"만기[가-힣]{0,2}\s?(?:주말|토요일|일요일|공?휴일)", "", text)))


def guide(bank: str, query: str) -> str | None:
    """고객이 직접 확인할 공식 주소. 질문 종류에 맞는 페이지가 없으면 그 은행 홈페이지, 모르는 은행이면 None."""
    kind = kind_of(query)
    pages, listed = GUIDES.get(bank, {}), PAGES.get(bank, {}).get(kind)
    return (listed[0] if listed else None) or pages.get(kind) or pages.get(None)


def kind_of(query: str) -> str | None:
    """검색어가 어느 목록에 해당하나. 외화 · 퇴직연금 · 청약처럼 목록에 없는 상품이면 None."""
    if re.search(r"외화|달러|퇴직연금|ISA|IRP|청약|신탁|전세|주택", query) or about_hours(query):      # 이용시간은 상품 페이지에 없다
        return None
    if re.search(r"(?:예금|적금|예\s?·?\s?적금)\s?(?:을\s)?담보|담보\s?대출", query):
        return LOAN
    if not re.search(r"해지|만기|이율|이자율|금리|일부|분할|인출", query):
        return None
    return SAVINGS if "적금" in query else DEPOSIT if "예금" in query else None


def to_text(body: bytes, content_type: str) -> tuple[str, str]:
    """(제목, 글). PDF와 HTML만."""
    if body[:5] == b"%PDF-":
        from pypdf import PdfReader
        return "", " ".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(body)).pages[:15])
    named = re.search(r"charset=[\"']?([\w-]+)", content_type + body[:3000].decode("ascii", "ignore"), re.I)
    try:
        page = body.decode(named.group(1) if named else "utf-8", "ignore")
    except LookupError:                                # 모르는 글자 코드 이름
        page = body.decode("utf-8", "ignore")
    title = re.search(r"(?is)<title[^>]*>(.*?)</title>", page)
    page = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>|<!--.*?-->", " ", page)
    clean = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip() for s in (title.group(1) if title else "", page)]
    return clean[0], clean[1]


def read(url: str) -> dict | None:
    """주소 하나를 읽어 검색 결과와 같은 모양으로. 안 되면 None (그러면 검색으로 찾는다)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept-Language": "ko"}), timeout=TIMEOUT) as response:
            title, text = to_text(response.read(MAX_BYTES), response.headers.get("Content-Type", ""))
    except Exception:
        return None
    return {"title": title, "url": url, "raw_content": text, "content": ""} if text else None


CACHE_SECONDS = 24 * 3600
_cache: dict = {}                                      # 주소: (읽은 때, 글). 주소는 목록에 있는 것뿐이라 늘어나지 않는다


def _read_cached(url: str) -> dict | None:
    kept = _cache.get(url)
    if kept and time.time() - kept[0] < CACHE_SECONDS:
        return kept[1]
    page = read(url)
    if page:
        _cache[url] = (time.time(), page)
    return page


def read_all(bank: str, query: str) -> list[dict]:
    urls = PAGES.get(bank, {}).get(kind_of(query), [])
    if not urls:
        return []
    with ThreadPoolExecutor(len(urls)) as pool:
        return [page for page in pool.map(_read_cached, urls) if page]
