"""은행 공식 페이지가 바뀌었는지 확인한다. 바뀐 것이 있으면 이슈에 쓸 글을 출력하고, 없으면 아무것도 출력하지 않는다. 실행(레포 루트):
  python scripts/check_bank_pages.py            # 지난번과 비교
  python scripts/check_bank_pages.py --update   # 확인하고 고친 뒤 지금 상태를 기준으로 저장
저장하는 것은 글이 아니라 지문(해시)과 유효기간뿐이다. .github/workflows/bank-pages.yml이 일주일에 한 번 돌린다.
shortcut: 새로 나온 상품은 찾지 않는다. 웹 검색으로 답하지 못하는 새 상품이 자주 보이면 은행의 상품 목록도 비교한다
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.tools import bank_interest, bank_pages, web_search  # noqa: E402

STATE = ROOT / "scripts/bank_pages_state.json"
SOON = timedelta(days=14)
_KEY = re.compile(r"중도\s?해지|만기\s?후|일부\s?해지|이용\s?시간|제\s?\d+\s?조")
_RATE = re.compile(r"\d+(?:\.\d+)?\s?%|[x×X]\s?\d+(?:\.\d+)?")


def targets() -> dict:
    """주소: (은행, 이름, 이자 계산표의 원본인가)"""
    out = {url: (bank, bank_pages.NAMES.get(url, kind), False) for bank, kinds in bank_pages.PAGES.items() for kind, urls in kinds.items() for url in urls}
    out |= {url: (bank, name, False) for bank, _, name, url in bank_pages.CATALOG}
    out |= {t.url: (bank, f"{t.product} 이자 계산표", True) for bank, tables in bank_interest.TABLES.items() for t in tables}
    return out


def fingerprint(text: str) -> dict:
    """words: 조건을 적은 글(숫자 뺌). rates: 그 글의 이율. 메뉴나 배너가 바뀌어도 달라지지 않게 조건 낱말 뒤 200자만 본다."""
    text = re.sub(r"\s+", " ", text)
    parts = sorted({text[m.start():m.start() + 200] for m in _KEY.finditer(text)})
    def digest(items):
        return hashlib.sha256("\n".join(items).encode()).hexdigest()[:16] if items else ""
    return {"words": digest(sorted({re.sub(r"[\d\s]", "", p) for p in parts})), "rates": digest([r for p in parts for r in _RATE.findall(p)])}


def look(url: str, today: date) -> dict | None:
    page = bank_pages.read(url) or bank_pages.read(url)        # 잠깐 끊긴 것을 바뀐 것으로 알리지 않게 한 번 더
    if page is None:
        return None
    when = web_search.judge_date(page["raw_content"], today)
    until = when["date"].split("~")[1] if when["status"] in ("valid", "expired") else None
    return {**fingerprint(page["raw_content"]), "until": until}


def problems(now: dict, before: dict, pages: dict, today: date) -> list[str]:
    out = []
    for url, (bank, name, table) in pages.items():
        new, old = now.get(url), before.get(url)
        said = []
        if new is None:
            said.append("페이지가 열리지 않아요. 주소가 바뀌었는지 확인하세요.")
        else:
            if new["until"] and date.fromisoformat(new["until"]) < today:
                said.append(f"유효기간이 {new['until']}에 끝났어요. 새 설명서를 찾으세요.")
            elif new["until"] and date.fromisoformat(new["until"]) <= today + SOON:
                said.append(f"유효기간이 {new['until']}에 끝나요.")
            if old and new["words"] != old["words"]:
                said.append("조건을 적은 글이 바뀌었어요." if new["words"] else "읽을 수 있는 글이 없어졌어요.")
            if table and old and new["rates"] != old["rates"]:
                said.append("이율 숫자가 바뀌었어요. `app/tools/bank_interest.py`의 계산표를 확인하세요.")
        if said:
            out.append(f"- **{bank} / {name}:** {' '.join(said)} ([링크]({url}))")
    return out


def main() -> None:
    today, pages = date.today(), targets()
    with ThreadPoolExecutor(6) as pool:
        now = dict(zip(pages, pool.map(lambda url: look(url, today), pages)))
    before = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    if "--update" in sys.argv:
        kept = {url: now[url] or before.get(url) for url in pages}
        STATE.write_text(json.dumps({u: x for u, x in kept.items() if x}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{sum(x is not None for x in now.values())}/{len(pages)}개를 읽고 저장함", file=sys.stderr)
        return
    found = problems(now, before, pages, today)
    if found:
        print(f"은행 공식 페이지 {len(pages)}개 중 확인할 것이 {len(found)}개 있어요 ({today}).\n\n" + "\n".join(found)
              + "\n\n고친 뒤 `python scripts/check_bank_pages.py --update`로 기준을 새로 저장하고 커밋하세요.")


if __name__ == "__main__":
    main()
