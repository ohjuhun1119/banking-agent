"""웹 검색 도구: 공식 사이트만, 유효기간이 끝난 자료는 빼고, 개인정보는 내보내지 않는다. 실제 검색은 하지 않는다."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import bank_rates  # noqa: E402
from app.tools import web_search as w  # noqa: E402

DAY = date(2026, 12, 29)


def page(url, text):
    return {"title": "t", "url": url, "raw_content": text}


@pytest.mark.parametrize("text, status", [
    ("준법감시인 심의필 제2021-0569-1호 (심의일: 2021.03.24) [유효기간: 2021.03.23~ 2023.02.01]", "expired"),
    ("준법감시인 심의필 2023-10545(2023.12.28~2024.12.31)", "expired"),
    ("유효기간: 2025.09.01 ~ 2027.08.31", "valid"),
    ("(유효기간 2020.1.1~2021.1.1) … 유효기간 2026.01.01~2026.12.31", "valid"),
    ("(2026.12.14 기준, 세금공제전)", "dated"),
    ("시행일 : 2020년 6월 17일 (수)", "dated"),
    ("2027.01.05 기준", "unknown"),
    ("이벤트 기간 2024.01.01~2024.02.01", "unknown"),
    ("2026.13.40 기준", "unknown")])
def test_the_date_in_the_document_decides_whether_it_is_still_good(text, status):
    assert w.judge_date(text, DAY)["status"] == status


def test_every_bank_we_know_has_an_official_site():
    assert set(w.SITES) == set(bank_rates.BANKS)


def test_only_official_and_unexpired_documents_reach_the_model(monkeypatch):
    sent = []
    monkeypatch.setattr(w, "fetch", lambda bank, query: sent.append(query) or [
        page("https://spot.wooribank.com/a", "중도해지이율 1개월 미만 0.1% 3개월 미만 0.3%"), page("https://wooribank.com.evil.kr/b", "가짜"), page("https://evilwooribank.com/c", "가짜"),
        page("https://wooribank.com/d.pdf", "유효기간: 2021.03.23~2023.02.01 옛 이율")])
    out = w.web_search("우리은행", "중도해지이율 010-1234-5678", DAY)
    assert [r["url"] for r in out["results"]] == ["https://spot.wooribank.com/a"] and "1개" in out["note"]
    assert out["results"][0]["date"] == "날짜가 적혀 있지 않음" and "1234" not in sent[0]


def test_a_failed_search_or_a_wrong_bank_is_told_to_the_model(monkeypatch):
    def broken(bank, query):
        raise TimeoutError("key=secret")
    monkeypatch.setattr(w, "fetch", broken)
    out = w.web_search("우리은행", "이율", DAY)
    assert out["status"] == "error" and "secret" not in str(out)
    assert w.web_search("없는은행", "이율")["status"] == "invalid_input" and w.web_search("우리은행", " ")["status"] == "invalid_input"


def test_a_long_page_is_cut_to_the_part_about_the_question():
    text = "메뉴 " * 600 + "중도해지이율 1개월 미만 0.1% 3개월 미만 0.3% " + "약관 " * 600
    part = w.passage([text], "정기예금 중도해지이율")
    assert "0.3%" in part and len(part) <= w.WIDTH + 2


def test_an_old_coupon_notice_on_a_page_does_not_throw_the_page_away():
    coupon = "금리우대쿠폰 준법감시인 심의필 2023-4573(2023.05.25~2024.12.31)"
    kept = w.freshness("https://spot.wooribank.com/pot/Dream?a=1", coupon + " 대출대상 직장인", "대출대상 직장인", DAY)
    assert kept["status"] == "unknown" and "확인 못 함" in kept["date"]
    assert w.freshness("https://spot.wooribank.com/pot/Dream?a=1", coupon, coupon, DAY)["status"] == "expired"
    assert w.freshness("https://spot.wooribank.com/bbs?cmd=download", coupon + " 대출대상", "대출대상", DAY)["status"] == "expired"


def test_the_passage_keeps_the_rates_after_the_heading():
    text = "정기예금 안내 " + "메뉴 " * 400 + "중도해지 이율 1개월 미만 0.1% 3개월 미만 0.3% 6개월 미만 0.5% 9개월 미만 0.7%" + " 유의사항" * 300
    assert "0.7%" in w.passage([text], "정기예금 중도해지이율")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(w.bank_pages, "read", lambda url: None)


def search(monkeypatch, *batches):
    calls = []
    w._cache.clear()
    monkeypatch.setattr(w, "fetch", lambda bank, query: calls.append(query) or batches[len(calls) - 1])
    return w.web_search("우리은행", "정기예금 중도해지이율", DAY), calls


RATES = "중도해지이율 1개월 미만 0.1% 3개월 미만 0.3%"


def test_other_products_are_dropped_when_the_asked_one_is_found(monkeypatch):
    out, calls = search(monkeypatch, [page("https://wooribank.com/fx", "외화정기예금 예치통화 USD " + RATES), page("https://wooribank.com/won", "정기예금 " + RATES)])
    assert [x["url"] for x in out["results"]] == ["https://wooribank.com/won"] and len(calls) == 1


def test_it_searches_once_more_and_marks_what_is_not_the_asked_product(monkeypatch):
    fx = page("https://wooribank.com/fx", "외화정기예금 예치통화 USD " + RATES)
    out, calls = search(monkeypatch, [fx], [fx, page("https://wooribank.com/save", "적금 적립식 " + RATES)])
    assert len(calls) == 2 and all("주의" in x for x in out["results"]) and "찾지 못했다" in out["note"]
    out, calls = search(monkeypatch, [fx], [page("https://wooribank.com/won", "정기예금 " + RATES)])
    assert [x["url"] for x in out["results"]] == ["https://wooribank.com/won"] and "note" not in out


def test_a_question_about_that_product_keeps_it():
    assert w.other_product("외화정기예금", "예치통화 USD", "외화정기예금 중도해지이율") is None


def test_an_old_document_is_used_when_only_it_has_the_answer(monkeypatch):
    old = page("https://wooribank.com/old.pdf", "정기예금 (2022.09.30 기준) " + RATES)
    out, calls = search(monkeypatch, [page("https://wooribank.com/menu", "정기예금 안내"), old])
    assert len(calls) == 1 and out["results"][0]["url"].endswith("old.pdf") and "오래됐다" in out["results"][0]["주의"] and "찾지 못했다" not in out.get("note", "")
    out, _ = search(monkeypatch, [old, page("https://wooribank.com/new", "정기예금 (2026.09.30 기준) " + RATES)])
    assert [x["url"][-3:] for x in out["results"]] == ["new", "pdf"]


def test_a_savings_page_without_its_name_near_the_rates_is_still_labelled(monkeypatch):
    text = "상품안내 광주FC적금 더 높은 곳을 향해! " + "안내 " * 400 + RATES
    out, _ = search(monkeypatch, [page("https://spot.wooribank.com/a", text)], [])
    assert "적금" in out["results"][0]["주의"] and "광주FC적금" in out["results"][0]["text"]
    menu, _ = search(monkeypatch, [page("https://spot.wooribank.com/a", "본문 바로가기 정기예금 자유적금 " + "안내 " * 400 + RATES)])
    assert "주의" not in menu["results"][0] and "바로가기" not in menu["results"][0]["text"]


SOURCE = [{"title": "정기예금", "text": "3개월 미만 연 0.10% 문의 1588-3388", "date": "2026-12-01 기준", "url": "https://spot.wooribank.com/a"}]


def test_unknown_phone_numbers_are_removed_and_known_ones_kept():
    said = "고객센터(1599-8000)나 대표전화 1588 3388, 신한(1599-sshinhan 등)에 문의하세요. 기간은 2026-12-01부터이고 1500만원입니다."
    assert w.drop_unknown_phones(said, SOURCE) == "고객센터나 대표전화 1588 3388, 신한에 문의하세요. 기간은 2026-12-01부터이고 1500만원입니다."


class Fake:
    """정해 둔 답을 차례로 돌려주는 가짜 모델."""
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(**reply) if isinstance(reply, dict) else AIMessage(reply)

    def stream(self, messages):
        from langchain_core.messages import AIMessageChunk
        for line in self.invoke(messages).content.splitlines(keepends=True):
            yield AIMessageChunk(line)


def flow_result(monkeypatch, careful, checker, luna):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "eval/web_search"))
    import flow
    monkeypatch.setattr(flow.w, "web_search", lambda *a: {"status": "ok", "bank": "우리은행", "results": SOURCE})
    quick = Fake({"content": "", "tool_calls": [{"name": "web_search", "args": {"bank": "우리은행", "query": "정기예금 중도해지"}, "id": "1"}]})
    seen = []
    got = flow.answer("우리은행 정기예금 중도해지 이율은?", quick, careful, checker, luna, lambda k, t: seen.append((k, t)))
    for name in ("run", "reading", "flow"):
        sys.modules.pop(name, None)
    return got, seen


OK = '{"product": true, "numbers": true, "grounded": true, "why": ""}'


def test_flow_shows_the_answer_first_and_keeps_it_when_the_check_passes(monkeypatch):
    luna = Fake()
    got, seen = flow_result(monkeypatch, Fake("3개월 미만 연 0.10% [자료 1]\n문의(1599-0000)"), Fake(OK), luna)
    assert got["by"] == "qwen4" and not luna.seen
    assert [k for k, _ in seen] == ["status", "status", "text", "text", "status", "done"]
    assert "1599" not in "".join(t for _, t in seen) + got["said"]


def test_flow_replaces_the_answer_when_a_check_fails(monkeypatch):
    for careful, checker in ((Fake("연 9%"), Fake(OK.replace('"numbers": true', '"numbers": false'))), (Fake("연 0.10% 条件"), Fake()),
                             (Fake("연 0.10%"), Fake("모르겠다")), (Fake(ConnectionError("끊김")), Fake())):
        luna = Fake("3개월 미만 연 0.10%")
        got, seen = flow_result(monkeypatch, careful, checker, luna)
        assert got["by"] == "luna" and seen[-1] == ("replace", "상품마다 조건이 다를 수 있어요.\n\n3개월 미만 연 0.10%") and "0.10%" in luna.seen[0][1].content
        assert not any("条件" in t for _, t in seen)


def test_listed_pages_are_read_before_searching(monkeypatch):
    monkeypatch.setattr(w.bank_pages, "read", lambda url: {"title": "중도해지이율", "url": url, "raw_content": "정기적금 정기적금 " + RATES, "content": ""})
    out, calls = search(monkeypatch)
    assert calls == [] and out["results"][0]["url"].startswith("https://spot.wooribank.com") and "주의" not in out["results"][0]


def test_it_searches_when_the_listed_page_does_not_answer(monkeypatch):
    monkeypatch.setattr(w.bank_pages, "read", lambda url: {"title": "메뉴", "url": url, "raw_content": "중도해지 안내 메뉴", "content": ""})
    out, calls = search(monkeypatch, [page("https://spot.wooribank.com/a", "정기예금 " + RATES)])
    assert len(calls) == 1 and out["results"][0]["url"] == "https://spot.wooribank.com/a"


def test_listed_urls_are_official_and_kinds_are_told_apart():
    pages = w.bank_pages
    assert all(w.official(url, bank) for bank, kinds in pages.PAGES.items() for urls in kinds.values() for url in urls)
    asked = {"정기예금 중도해지 이율": "예금", "적금 만기 전 해지 이자": "적금", "예금담보대출 한도 금리": "예금담보대출", "예금 담보로 대출 한도": "예금담보대출",
             "외화예금 중도해지": None, "주택담보대출 금리": None, "신용대출 서류": None, "정기예금 가입 대상": None}
    assert {q: pages.kind_of(q) for q in asked} == asked


def test_loan_passage_is_the_one_with_the_limit_not_the_menu():
    text = "예금담보대출 신용대출 전세대출 " * 60 + "안내 " * 400 + "담보제공: 예금담보대출은 예금잔액의 95% 이내로 가능"
    assert "95%" in w.passage([text], "예금담보대출 한도 금리")


def test_the_product_is_named_by_code():
    page = {"url": "https://www.kjbank.com/a", "title": "상품안내", "text": "(글 첫머리: 광주은행 상품안내 광주FC적금 더 높은 곳을 향해!) 중도해지금리"}
    listed = {"url": w.bank_pages.PAGES["카카오뱅크"]["예금"][0], "title": "정기예금 | 카카오뱅크", "text": "중도해지금리"}
    vague = {"url": "https://www.kjbank.com/b", "title": "정기예금", "text": "거치식예금 안내"}
    assert [w.product_of(s) for s in (page, listed, vague)] == ["광주FC적금", "카카오뱅크 정기예금", None]
    assert w.products_line([page, page]) == "찾아본 상품 자료: 광주FC적금. 상품마다 조건이 다를 수 있어요.\n\n" and w.products_line([]) == ""


def test_an_official_address_follows_an_answer_that_was_not_found():
    said = "만기후 이율은 자료에서 확인하지 못했습니다."
    assert "https://banking.kdb.co.kr" in w.where_to_look(said, "KDB산업은행", "정기예금 만기 지나면 이율이 몇 %예요?")
    assert w.where_to_look("이율은 연 0.1%입니다.", "KDB산업은행", "정기예금 이율") == "" == w.where_to_look(said, None, "이율")
    assert all(w.official(url, bank) for bank, kinds in w.bank_pages.GUIDES.items() for url in kinds.values())
    assert all(w.bank_pages.guide(bank, "정기예금 중도해지 이율") for bank in w.SITES)


def test_an_unchecked_answer_is_not_kept_when_luna_is_down(monkeypatch):
    class Down:
        def invoke(self, messages):
            raise ConnectionError
    got, seen = flow_result(monkeypatch, Fake("연 9%"), Down(), Down())
    assert got["by"] == "none" and seen[-1][0] == "replace" and "연 9%" not in got["said"] and "https://" in got["said"]


OLD_DOC = ("https://wooribank.com/d.pdf", "가나 정기예금 (유효기간: 2024.01.01~2025.12.31) 중도해지이율 1개월 미만 0.1% 3개월 미만 0.3%")
NEW_DOC = ("https://wooribank.com/n.pdf", "다라 정기예금 (유효기간: 2026.01.01~2027.12.31) 중도해지이율 1개월 미만 0.2% 3개월 미만 0.4%")


def test_an_expired_document_is_used_only_when_nothing_current_answers(monkeypatch):
    docs = [page(*OLD_DOC)]
    monkeypatch.setattr(w, "fetch", lambda bank, query: docs)
    monkeypatch.setattr(w, "_cache", {})
    out = w.web_search("우리은행", "정기예금 중도해지이율", DAY)
    assert out["results"][0]["ended"] == "2025-12-31" and "끝난 설명서" in out["results"][0]["주의"]
    assert "2025년 12월 31일에 끝났어요" in w.ended_line(out["results"]) and w.ended_line([{"title": "", "url": "", "text": ""}]) == ""
    assert w.web_search("우리은행", "정기예금 중도해지이율", DAY, joining=True)["results"] == []             # 새로 가입하려는 사람에게는 주지 않는다
    docs = [page(*OLD_DOC), page(*NEW_DOC)]
    w._cache.clear()
    first = w.web_search("우리은행", "정기예금 중도해지이율", DAY)
    assert [r["url"] for r in first["results"]] == [NEW_DOC[0]]
    again = w.web_search("우리은행", "정기예금 중도해지이율", DAY, given=first["results"])["results"]      # 유효한 자료에 답이 없어 다시 찾을 때
    assert OLD_DOC[0] in [r["url"] for r in again]
    joined = w.web_search("우리은행", "정기예금 중도해지이율", DAY, joined=date(2025, 3, 2))["results"]
    assert joined[0]["url"] == OLD_DOC[0]                                                                 # 가입한 날에 쓰던 설명서를 먼저


def test_how_many_times_it_renews_is_taken_from_a_long_page():
    page = "정기예금 자동 가입 안내 연 3.61% 연 3.5% 12개월 6개월 " * 40 + "재예치 기본금리 3.1% 만기 후 1개월 50% 6개월 30% " + "재예치 만기 시 해지방법을 자동 재예치로 신청한 경우 2회 재예치됩니다. " + "특이사항 안내 " * 200
    assert "2회 재예치" in w.passage([page], "정기예금 자동연장 최대 연장 횟수 약관")
