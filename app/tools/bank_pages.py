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


# (은행, 종류, 이름, 주소). 질문에 맞는 페이지를 골라 그때 읽는다. 문서의 글은 저장하지 않는다 (복제를 막는 은행이 있다).
# 2026-12-30에 하나씩 열어 이름과 내용을 확인했다. KB국민은행 · 광주은행(robots.txt 읽기를 거부) · IBK기업은행 · 카카오뱅크(글을 읽을 수 있는 새 페이지를 찾지 못함)는 없다.
HOURS, AFTER, TERMS = "이용시간", "만기후", " 약관"
CATALOG = [
    ("하나은행", "이용시간", "이용시간안내", "https://www.kebhana.com/cont/info/info01/info0102/index.jsp"),
    ("하나은행", "적금", "급여하나 월복리 적금", "https://image.kebhana.com/cont/download/documents/manual/0100272000101_20260731_m.pdf"),
    ("하나은행", "적금", "(내맘) 적금", "https://image.kebhana.com/cont/download/documents/manual/0100277000101_20260803_m.pdf"),
    ("하나은행", "적금", "(아이) 꿈하나 적금", "https://www.kebhana.com/cont/mall/mall08/mall0801/mall080102/1452125_115157.jsp"),
    ("하나은행", "예금", "고단위 플러스 정기예금", "https://www.kebhana.com/cont/mall/mall08/mall0801/mall080101/1419600_115126.jsp"),
    ("신한은행", "예금", "신한 My플러스 정기예금", "https://img.shinhan.com/sbank2016/seol/20230823000001510010LC000030.PDF?1784647846267"),
    ("신한은행", "예금", "신한 S드림 정기예금", "https://img.shinhan.com/sbank2016/seol/20140616507600000056LC000030.PDF?1790522402234"),
    ("신한은행", "예금", "쏠편한 정기예금", "https://img.shinhan.com/sbank2016/seol/20180220862400000039LC000030.PDF"),
    ("신한은행", "적금", "신한 사업자 성공기원적금", "https://img.shinhan.com/sbank2016/seol/20120702201600000055LC000030.PDF?1784820013233"),
    ("신한은행", "적금", "신한 다둥이 상생 적금", "https://img.shinhan.com/sbank2016/seol/20250306000001320004LC000030.PDF?1773933756918"),
    ("우리은행", "예금", "우리 첫거래우대 정기예금", "https://spib.wooribank.com/pib/pot/mall/comm/download.jsp?PLM_BIZ_DSCD=01&PLM_ANX_SAVE_FILE_NM=PLM_P010002487_DA001_20251114074347000901.pdf&PLM_ATFL_NM=%EC%83%81%ED%92%88%EC%84%A4%EB%AA%85%EC%84%9C_%EC%9A%B0%EB%A6%AC%20%EC%B2%AB%EA%B1%B0%EB%9E%98%EC%9A%B0%EB%8C%80%20%EC%A0%95%EA%B8%B0%EC%98%88%EA%B8%88.pdf"),
    ("우리은행", "적금", "우리 SUPER주거래 적금", "https://spot.wooribank.com/pot/pot/mall/comm/download.jsp?PLM_BIZ_DSCD=01&PLM_ANX_SAVE_FILE_NM=PLM_P010000110_DA001_20250902104038000257.pdf&PLM_ATFL_NM=%E3%80%8C%EC%9A%B0%EB%A6%AC%20SUPER%EC%A3%BC%EA%B1%B0%EB%9E%98%20%EC%A0%81%EA%B8%88%E3%80%8D%20%EC%83%81%ED%92%88%EC%84%A4%EB%AA%85%EC%84%9C.pdf"),
    ("우리은행", "적금", "삼성월렛머니 우리 적금", "https://spot.wooribank.com/pot/pot/mall/comm/download.jsp?PLM_BIZ_DSCD=01&PLM_ANX_SAVE_FILE_NM=PLM_P010002576_DA001_20251015104441000179.pdf&PLM_ATFL_NM=%EC%83%81%ED%92%88%EC%84%A4%EB%AA%85%EC%84%9C_%EC%82%BC%EC%84%B1%EC%9B%94%EB%A0%9B%EB%A8%B8%EB%8B%88+%EC%9A%B0%EB%A6%AC+%EC%A0%81%EA%B8%88.pdf"),
    ("우리은행", "예금 약관", "거치식예금약관", "https://spot.wooribank.com/pot/pot/mall/comm/download.jsp?PLM_BIZ_DSCD=00&PLM_ANX_SAVE_FILE_NM=PLM_P00XXXXXXX_A0102_20211213142401000408.pdf&PLM_ATFL_NM=%EC%A0%95%EA%B8%B0%EC%98%88%EA%B8%88%EC%95%BD%EA%B4%80.pdf"),
    ("우리은행", "적금 약관", "적립식예금약관", "https://spib.wooribank.com/pib/pot/mall/comm/download.jsp?PLM_BIZ_DSCD=00&PLM_ANX_SAVE_FILE_NM=PLM_P00XXXXXXX_A0104_20180503000100000989.pdf&PLM_ATFL_NM=%EC%A0%81%EB%A6%BD%EC%8B%9D%EC%98%88%EA%B8%88%EC%95%BD%EA%B4%80_0.pdf"),
    ("NH농협은행", "적금", "NH희망채움적금", "https://img.nonghyup.com/file/ebank/product/guide/10001043_pi.pdf"),
    ("NH농협은행", "적금", "NH올원e적금", "https://nhlink.nonghyup.com/content/nhbank/html/sf/mk/dt/dt10001314_02.html"),
    ("NH농협은행", "예금", "NH내가Green초록세상예금", "https://nhlink.nonghyup.com/content/nhbank/html/sf/mk/dt/dt10001113_02.html"),
    ("NH농협은행", "예금 약관", "예금거래기본약관 · 거치식예금약관", "https://img.nonghyup.com/bank/s_deposit/2_22_220718.pdf"),
    ("케이뱅크", "이용시간", "이용시간안내", "https://www.kbanknow.com/web/customer/use-info/info?tab=use-time"),
    ("케이뱅크", "적금", "주거래우대 자유적금", "https://www.kbanknow.com/web/product/deposit/primary-saving"),
    ("케이뱅크", "적금", "궁금한 적금", "https://www.kbanknow.com/web/product/deposit/curious-saving"),
    ("케이뱅크", "적금", "챌린지박스", "https://www.kbanknow.com/web/product/deposit/challengebox"),
    ("케이뱅크", "적금", "마이키즈 적금", "https://www.kbanknow.com/web/product/deposit/mykids-saving"),
    ("토스뱅크", "이용시간", "이용시간 안내", "https://www.tossbank.com/customer/guide"),
    ("SC제일은행", "이용시간", "이용시간 안내", "https://www.standardchartered.co.kr/hp/cms/cm/kr_et/HP_CM_CM_Pop081.jsp"),
    ("Sh수협은행", "만기후", "만기후 금리 변경 안내", "https://biz.suhyup-bank.com/ib20/mnu/CBM00970?num=5812&boardGroup=0&boardTable=0"),
    ("KDB산업은행", "이용시간", "이용시간안내", "https://www.kdb.co.kr/BZCOWS00N00.act?_mnuId=IHIHCS0046&wcmsPath=%2Fhmp%2Fco%2Fsg%2Fug%2FCOSGUG0900.html"),
    ("KDB산업은행", "예금", "KDB 정기예금", "https://file.kdb.co.kr/fileView?groupId=A0D12CED-4268-8EBA-C8D1-312DFD59F3AA&fileId=A2DB26C8-1F4E-74B1-C6C3-BE5BB5CC709B"),
    ("KDB산업은행", "예금", "KDB Hi 정기예금", "https://file.kdb.co.kr/fileView?groupId=C084A280-3A4D-9D5F-5BC7-4E923E13C0F6&fileId=68CFDB2B-E10D-C7E7-FD72-120028D4A78D"),
    ("KDB산업은행", "적금", "KDB Hi 자유적금", "https://file.kdb.co.kr/fileView?groupId=6B2DEC3A-166A-F981-3890-E52CBC2D89A8&fileId=00F210D0-747C-6569-FE3D-9C925292405A"),
    ("KDB산업은행", "적금", "KDB 일반 정기적금", "https://file.kdb.co.kr/fileView?groupId=39934177-FB00-0D74-B364-96C47E7B201D&fileId=B15273D5-6311-196F-3F31-C5FCA5462D4A"),
    ("iM뱅크", "이용시간", "모바일뱅킹 이용시간", "https://www.imbank.co.kr/cms/fsv/sdb_2/sdb_21/sdb_213/sdb_2131/1192963_3992.html"),
    ("iM뱅크", "예금", "iM스마트예금", "https://www.imbank.co.kr/upload/newbbs/FNM001/202504230910294354932764.pdf"),
    ("iM뱅크", "예금", "자유만기회전예금", "https://www.imbank.co.kr/cms/fnm/deposit/product/03/1190553_2391.html"),
    ("iM뱅크", "예금", "복리회전예금", "https://www.imbank.co.kr/cms/fnm/deposit/product/03/1190701_2391.html"),
    ("iM뱅크", "적금", "iM청년미래적금", "https://www.imbank.co.kr/upload/newbbs/FNM001/202606221008518565279314.pdf"),
    ("iM뱅크", "예금 약관", "거치식예금약관", "https://www.imbank.co.kr/down/ok01_181204.pdf"),
    ("경남은행", "예금", "The든든예금", "https://m.knbank.co.kr/ib20/mnu/MBWSFM020101000?FNC_PRD_DIS_CD=01&FNC_PRD_NO=0000210872"),
    ("경남은행", "예금", "회전정기예금", "https://www.knbank.co.kr/ib20/fil/FPMDPT230DETA01M"),
    ("경남은행", "적금", "주거래 프리미엄적금", "https://m.knbank.co.kr/ib20/mnu/MBWSFM030103000?FNC_PRD_NO=0000203950&FNC_PRD_DIS_CD=01"),
    ("전북은행", "이용시간", "이용시간", "https://www.jbbank.co.kr/used_info_time.act"),
    ("부산은행", "예금 약관", "거치식예금약관", "https://www.busanbank.co.kr/vupload/customer/fia/basic/%EA%B1%B0%EC%B9%98%EC%8B%9D%EC%98%88%EA%B8%88%EC%95%BD%EA%B4%80(1)(1).pdf"),
    ("제주은행", "이용시간", "이용시간안내", "https://www.jejubank.co.kr/hmpg/csct/useGdnc/useTktm.do"),
]

NAMES |= {url: name for _, kind, name, url in CATALOG if kind in (DEPOSIT, SAVINGS)}
_SURE = {url for _, kind, _, url in CATALOG if kind not in (DEPOSIT, SAVINGS)}     # 이율표가 아니라 숫자 수로 고르지 않는다
_AFTER_MATURITY = re.compile(r"만기\s?(?:일\s?)?(?:가\s|이\s)?(?:후|이후|경과|지나|지난|넘)")
_HOURS = re.compile(r"주말|토요일|일요일|공휴일에도|밤에|야간|새벽|24시간|몇\s?시|(?:이용|신청|가능한?|해지|영업|운영)\s?시간")


def about_hours(text: str) -> bool:
    """언제 이용할 수 있는지를 묻나. '만기일이 주말이면'은 이용시간이 아니라 상품 조건이다."""
    return bool(_HOURS.search(re.sub(r"만기[가-힣]{0,2}\s?(?:주말|토요일|일요일|공?휴일)", "", text)))


def after_maturity(text: str) -> bool:
    return bool(_AFTER_MATURITY.search(text))


def _plain(text: str) -> str:
    return re.sub(r"[^가-힣A-Za-z0-9]", "", text).lower()


def named(bank: str, query: str) -> list[str]:
    """검색어에 이름이 나온 상품의 주소. '예금' · '적금'을 뺀 이름이 네 글자를 넘으면 그것만 나와도 그 상품으로 본다. 여럿이면 이름이 가장 긴 것."""
    text, hits = _plain(query), []
    pages = [u for b, kind, _, u in CATALOG if b == bank and kind in (DEPOSIT, SAVINGS)] + [u for kind in (DEPOSIT, SAVINGS) for u in PAGES.get(bank, {}).get(kind, []) if u in NAMES]
    for url in pages:
        full = _plain(NAMES[url]).replace(_plain(bank), "")            # '카카오뱅크 정기예금'이 은행 이름만으로 걸리지 않게
        short = re.sub(r"(?:정기|자유)?(?:예금|적금)$", "", full)
        if full not in ("정기예금", "자유적금") and (full in text or (len(short) >= 4 and short in text)):
            hits.append((len(full), url))
    return [url for size, url in hits if size == max(hits)[0]][:1]


def urls_for(bank: str, query: str) -> list[str]:
    """질문에 맞는 페이지: 이용시간 → 이름을 말한 상품 → 만기 후 금리 공지 → 그 종류의 대표 상품."""
    def of(kind):
        return [u for b, k, _, u in CATALOG if b == bank and k == kind]
    if about_hours(query):
        return of(HOURS)
    kind = kind_of(query)
    return named(bank, query) or (of(AFTER) if after_maturity(query) else []) or PAGES.get(bank, {}).get(kind) or (of(kind)[:2] if kind else [])


def more_for(bank: str, query: str) -> list[str]:
    """처음 준 페이지에 답이 없을 때 함께 볼 예금 약관과 같은 종류의 다른 상품."""
    if about_hours(query) or not re.search(r"예금|적금", query) or re.search(r"담보|대출|외화|청약|퇴직연금|카드", query):
        return []
    kind = SAVINGS if "적금" in query else DEPOSIT
    return [u for wanted in (kind + TERMS, kind) for b, k, _, u in CATALOG if b == bank and k == wanted]


def guide(bank: str, query: str) -> str | None:
    """고객이 직접 확인할 공식 주소. 질문 종류에 맞는 페이지가 없으면 그 은행 홈페이지, 모르는 은행이면 None."""
    kind = kind_of(query)
    pages, listed = GUIDES.get(bank, {}), urls_for(bank, query) if about_hours(query) else PAGES.get(bank, {}).get(kind)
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
    return {"title": title, "url": url, "raw_content": text, "content": "", "sure": url in _SURE} if text else None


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


def read_all(urls: list[str]) -> list[dict]:
    if not urls:
        return []
    with ThreadPoolExecutor(len(urls)) as pool:
        return [page for page in pool.map(_read_cached, urls) if page]
