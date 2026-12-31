"""새 문항 50개에서 세 API 모델이 모두 틀린 문제와 '1년을 365일로' (2026-12-30). 모델이 아니라 코드가 막던 것이다."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "rag")]
import search  # noqa: E402
from app import graph as g, questions  # noqa: E402
from app.answer_check import ungrounded_terms  # noqa: E402
from app.slots import fill_missing_from_text, message_slots, own_values_only  # noqa: E402
from tests import test_graph as tg  # noqa: E402

TODAY = "2026-12-30"


# 두 자리 연도
@pytest.mark.parametrize("text", ["8천만원 26.10.12 가입 28.10.12 만기", "8천만원 26/10/12 가입 28/10/12 만기", "8천만원 26-10-12에 가입, 28-10-12 만기"])
def test_two_digit_years_are_read(text):
    got = message_slots(text, date(2026, 12, 30))
    assert (got["start_date"], got["maturity_date"], got["principal"]) == (date(2026, 10, 12), date(2028, 10, 12), 80_000_000)


@pytest.mark.parametrize("text", ["02-26-1012로 전화 가입", "버전 26.10.12.3 가입", "26.13.40 가입", "12.10.26 가입", "026-10-12 가입", "금리 26.10 가입"])
def test_other_numbers_are_not_read_as_dates(text):
    assert "start_date" not in message_slots(text, date(2026, 12, 30))


# 이어지는 말
@pytest.mark.parametrize("text", ["통장이랑 도장을 잃어버렸는데 전화로 신고해도 되나요? 그다음에 뭐 더 해야 해요?", "만기 지나고 5년 넘게 안 찾으면 돈이 없어지나요? 어디서 조회하고 찾을 수 있어요?",
                                  "압류된 예금도 찾을 수 있나요? 그 후에는 어떻게 신청해야 하나요?", "위법계약해지를 요구하면 은행은 며칠 안에 답을 주나요? 해지 수수료도 내야 해요?"])
def test_a_question_that_continues_the_last_one_is_not_split(text):
    assert questions.split(text) == [(text, text)]


@pytest.mark.parametrize("text", ["예금자보호 되나요? 어디서 맛집 찾을 수 있어요?", "예금자보호 되나요? 그다음에 부산 여행 코스 추천해 주세요", "예금자보호 되나요? 어떻게 하면 살이 빠지나요?",
                                  "중도해지하면 이자가 어떻게 돼요? 해지 수수료도 내야 해요?"])
def test_other_questions_are_still_split(text):
    assert len(questions.split(text)) == 2


def test_an_illegal_contract_answer_may_say_there_is_no_cost():
    state = lambda q: {"messages": [g.HumanMessage(q)], "today": TODAY}  # noqa: E731
    reply = g.AIMessage(content="요구가 정당하면 수수료 등 추가 비용 없이 해지할 수 있어요.")
    done = [g.AIMessage(content="", tool_calls=[{"name": "search_terms", "args": {"query": "x"}, "id": "1"}]), g.ToolMessage(content='{"status": "ok", "results": []}', tool_call_id="1", name="search_terms")]
    for q, problem in (("위법계약해지하면 수수료도 내야 해요?", None), ("중도해지하면 수수료도 내야 해요?", "fee")):
        s = state(q)
        s["messages"] += done
        assert g.check_reply(reply, s)[0] == problem, q


# 1년을 365일로
def test_the_day_count_explanation_is_not_a_period():
    seen = ["나누는 수 365일, 경과 171일"]
    for text in ("1년을 365일로 가정했습니다.", "1년은 365일로 봤어요.", "1년 기준 365일입니다."):
        assert ungrounded_terms(text, seen) == [], text
    assert ungrounded_terms("1년 만기이고 365일로 나눠요.", seen) == ["1년"] and ungrounded_terms("1년을 366일로 봤어요.", seen) == ["366일"]


# 일부해지 이자
def calc(i, principal):
    return {"name": "calc_interest", "id": f"c{i}", "args": {"principal": principal, "start_date": "2026-01-20", "maturity_date": "2027-01-20", "termination_date": TODAY, "base_rate": 3.3}}


def ask(question, *principals):
    seen = []

    class Model:
        def invoke(self, msgs, *a, **k):
            seen.append(msgs)
            if not isinstance(msgs[-1], g.ToolMessage):
                return g.AIMessage(content="", tool_calls=[calc(i, p) for i, p in enumerate(principals)])
            return g.AIMessage(content="계산했어요. 예금 이자는 근거를 확인해 주세요.")
    a = g.Agent(model=Model(), search_fn=tg.rule_search())
    return a, a.ask(question, "s", today=TODAY), [str(m.content) for m in seen[-1] if isinstance(m, g.ToolMessage)]


BASE = "2026년1월20일에 5천만원 1년만기(2027년1월20일) 기본금리 3.3%로 가입했는데요 "


def test_full_and_partial_interest_are_both_calculated():
    a, res, tools = ask(BASE + "오늘 전액해지하면 이자얼마고 2천만원만 일부해지하면 이자는 얼마예요", 50_000_000, 20_000_000)
    cards = [c for c in res["evidence"] if c["kind"] == "계산"]
    assert ["1,318,980원" in cards[0]["summary"], "527,592원" in cards[1]["summary"]] == [True, True]
    assert "일부해지하는 금액" not in tools[0] and "일부해지하는 금액" in tools[1]
    assert a.graph.get_state({"configurable": {"thread_id": "s"}}).values["confirmed"]["principal"] == 50_000_000      # 예금 전체의 원금을 기억한다


def test_too_little_left_is_said_and_a_normal_question_has_no_note():
    assert "100만 원이 남지 않아" in ask(BASE + "오늘 4950만원만 일부해지하면 이자 얼마예요?", 49_500_000)[2][0]
    assert "100만 원보다 적으면" in ask(BASE + "오늘 50만원만 일부해지하면 이자 얼마예요?", 500_000)[2][0]
    assert "일부해지" not in ask(BASE + "오늘 해지하면 이자 얼마예요?", 50_000_000)[2][0]


# 예금이 둘일 때 다른 예금의 값을 쓰지 않는다 (새 문항 50개, 2026-12-30)
TWO = ("예금이 두 개 있는데요. 첫 번째는 2026년 1월 10일 가입, 만기 2027년 1월 10일, 1,100만원, 기본금리 연 3.2%짜리고 두 번째는 2026년 4월 20일 가입, 만기 2027년 4월 20일, 2,000만원짜리인데 "
       "둘 다 오늘 중도해지하면 이자가 얼마씩 나오나요?")
FIRST = {"principal": 11_000_000, "start_date": "2026-01-10", "maturity_date": "2027-01-10", "termination_date": TODAY}
SECOND = {"principal": 20_000_000, "start_date": "2026-04-20", "maturity_date": "2027-04-20", "termination_date": TODAY}


@pytest.mark.parametrize("given", [None, 3.2])
def test_the_rate_of_one_deposit_is_not_used_for_another(given):
    extra = {} if given is None else {"base_rate": given}
    a, _ = tg.agent(lambda msgs, n: tg.ai(tg.call("calc_interest", **FIRST), tg.call("calc_interest", **SECOND, **extra)) if n == 1 else g.AIMessage(content="첫 번째는 297,971원이고, 두 번째는 기본금리를 알려 주세요."))
    res = a.ask(TWO, "two", today=TODAY)
    assert [t["status"] for t in res["trace"]] == ["ok", "need_base_rate"]
    assert "base_rate" not in res["confirmed"]


@pytest.mark.parametrize("more, args, rate", [
    ("두 번째는 기본금리 2.9%예요", SECOND, 2.9), ("두 번째는 기본금리 2.9%예요", FIRST, 3.2)])
def test_a_later_answer_fills_only_the_deposit_without_a_rate(more, args, rate):
    got, _, skip = own_values_only(args, [TWO, more], date(2026, 12, 30))
    assert fill_missing_from_text(got, [TWO, more], date(2026, 12, 30), skip)[0]["base_rate"] == rate


@pytest.mark.parametrize("texts, args, rate", [
    (["1000만원은 2026년 1월 10일에, 2000만원은 2026년 4월 20일에 가입했어요. 둘 다 1년 만기고 기본금리는 3.2%예요."], SECOND, 3.2),                  # 함께 말한 금리
    (["2026년 1월 10일에 1000만원, 2026년 4월 20일에 2000만원 넣었고 기본금리는 둘 다 3.2%예요."], FIRST, 3.2),
    (["2026년 1월 10일에 1100만원 1년 만기 기본금리 3.2%로 넣은 거 이자?", "아 가입일은 2026년 1월 12일이에요"], {**FIRST, "start_date": "2026-01-12"}, 3.2),      # 고쳐 말한 가입일
    (["2026년 1월 10일에 1100만원 1년 만기 기본금리 3.2%로 넣은 거 이자?", "3000만원이면요?"], {**FIRST, "principal": 30_000_000}, 3.2),
    (["2026년 1월 10일에 1100만원 1년 만기 기본금리 3.2%로 넣은 거 이자?", "그럼 2026년 4월 20일에 2000만원 1년 만기로 넣은 건요?"], SECOND, None),      # 새 예금
    (["2026년 1월 10일에 가입한 1100만원(기본금리 3%)이랑 2026년 4월 20일에 가입한 2000만원(기본금리 2.8%) 이자요"], FIRST, 3.0)])
def test_a_rate_said_for_both_is_shared_and_a_new_deposit_starts_without_one(texts, args, rate):
    got, _, skip = own_values_only({**args, "base_rate": 3.2 if rate != 3.0 else 2.8}, texts, date(2026, 12, 30))
    assert fill_missing_from_text(got, texts, date(2026, 12, 30), skip)[0].get("base_rate") == rate


@pytest.mark.parametrize("args, maturity", [({"principal": 10_000_000, "base_rate": 2.8}, "2028-01-10"), ({"principal": 10_000_000, "base_rate": 3.2}, "2027-01-10")])
def test_a_missing_maturity_comes_from_the_right_deposit(args, maturity):
    text = "2026년 1월 10일에 1000만원씩 두 개 가입했는데 하나는 1년 만기 기본금리 3.2%, 하나는 2년 만기 기본금리 2.8%예요."
    assert own_values_only({"start_date": "2026-01-10", **args}, [text], date(2026, 12, 30))[0]["maturity_date"] == maturity
    assert own_values_only({"start_date": "2026-01-10", "maturity_date": maturity, **args}, [text], date(2026, 12, 30))[1] == {}      # '1000만원씩'은 두 예금 모두의 원금이다
    more = ["2026년 1월 10일에 1000만원 1년 만기 기본금리 3.2%로 가입했어요.", "같은 날 2000만원도 1년 만기로 넣었는데 그건 이자가 얼마예요?"]
    assert own_values_only({"start_date": "2026-01-10", "principal": 20_000_000}, more, date(2026, 12, 30))[0] == {"start_date": "2026-01-10", "principal": 20_000_000, "maturity_date": "2027-01-10"}


def _rate(texts, principal, maturity="2027-01-10", given=None):
    args = {"start_date": "2026-01-10", "principal": principal, "maturity_date": maturity} | ({"base_rate": given} if given else {})
    got, _, skip = own_values_only(args, texts, date(2026, 12, 30))
    return fill_missing_from_text(got, texts, date(2026, 12, 30), skip)[0].get("base_rate")


# 가입일이 같아도 원금이나 만기일이 다르면 다른 예금이다
@pytest.mark.parametrize("texts, principal, maturity, rate", [
    (["2026년 1월 10일에 예금 두 개를 넣었어요. 하나는 1000만원 1년 만기 기본금리 3.2%, 하나는 2000만원 1년 만기예요."], 10_000_000, "2027-01-10", 3.2),
    (["2026년 1월 10일에 예금 두 개를 넣었어요. 하나는 1000만원 1년 만기 기본금리 3.2%, 하나는 2000만원 1년 만기예요."], 20_000_000, "2027-01-10", None),
    (["2026년 1월 10일에 1000만원씩 두 개 가입했는데 하나는 1년 만기 기본금리 3.2%, 하나는 2년 만기 기본금리 2.8%예요."], 10_000_000, "2028-01-10", 2.8),
    (["2026년 1월 10일에 1000만원 1년 만기 3.2%로 가입하고, 2026년 1월 10일에 2000만원 1년 만기로 하나 더 가입했어요."], 20_000_000, "2027-01-10", None),
    (["2026년 1월 10일에 1000만원이랑 2000만원 두 개를 1년 만기로 가입했어요. 기본금리는 3.2%예요."], 20_000_000, "2027-01-10", 3.2),
    (["2026년 1월 10일에 1000만원 1년 만기 기본금리 3.2%로 가입했어요.", "같은 날 2000만원도 넣었는데 그건 이자가 얼마예요?"], 20_000_000, "2027-01-10", None)])
def test_deposits_opened_on_the_same_day_are_told_apart(texts, principal, maturity, rate):
    for given in (None, 3.2):
        assert _rate(texts, principal, maturity, given) == rate


@pytest.mark.parametrize("texts, principal", [
    (["2026년 1월 10일에 3000만원을 1년 만기(2027년 1월 10일), 기본금리 3.2%로 가입했는데 1000만원만 일부해지하면 이자가 얼마예요?"], 10_000_000),
    (["2026년 1월 10일에 3000만원을 1년 만기 기본금리 3.2%로 가입했어요. 오늘 해지하면요?", "1000만원이면요?"], 10_000_000),
    (["2026년 1월 10일에 가입한 1000만원 예금, 2027년 1월 10일 만기, 기본금리 3.2%예요. 1000만원 이자가 얼마예요?"], 10_000_000)])
def test_one_deposit_keeps_its_rate(texts, principal):
    assert _rate(texts, principal) == 3.2


def test_other_missing_values_are_not_borrowed_either():
    text = "2026-01-10에 넣은 1000만원 2027-01-10 만기 3.2%짜리, 2026-04-20에 넣은 건 금액이 기억 안 나요. 오늘 해지하면 이자가 얼마예요?"
    got, dropped, skip = own_values_only({"start_date": "2026-04-20", "principal": 10_000_000, "maturity_date": "2027-01-10"}, [text], date(2026, 12, 30))
    filled, _ = fill_missing_from_text(got, [text], date(2026, 12, 30), skip)
    assert set(dropped) == {"principal", "maturity_date"} and not {"principal", "maturity_date", "base_rate"} & set(filled)


# 질문과 상담 요청이 한 문장에 묶인 말
@pytest.mark.parametrize("text", [
    "이 예금 예금자보호 얼마까지 되는지 알려주고요, 제 계좌에 압류 문제로 직접 물어볼 게 있어서 상담원 연결도 좀 부탁합니다.", "예금자보호 한도 알려주시고요 상담원도 연결해 주세요",
    "예금자보호 되는지 알려주세요 상담원 연결도 부탁드려요", "예금자보호 되나요 상담원 연결해줘", "예금자보호 한도랑 상담원 연결 부탁드려요", "상담원 연결 부탁드리고 예금자보호 한도도 알려주세요",
    "상담원 연결해 주시고요, 휴면예금이 뭔지도 알려주세요", "만기 지나면 이자 어떻게 되는지 설명해 주시면서 상담원 연결도 부탁해요", "일부해지 가능한지 알려준 다음에 상담원 연결해줘",
    "일부해지 몇 번까지 되는지 궁금하고요 상담사 연결도 해주세요"])
def test_the_question_beside_a_handoff_request_is_answered_first(text):
    parts = questions.split(text)
    assert len(parts) == 2 and [g.handoff_request(p[0]) for p in parts] == [False, True]


@pytest.mark.parametrize("text", ["일부해지 되는지 보고 안 되면 상담원 연결해 주세요", "압류 문제로 물어볼 게 있어서 상담원 연결 부탁합니다", "제 계좌 압류 해결 방법을 상담원에게 직접 물어보고 싶으니 연결해 주세요",
                                  "중도해지 이자가 얼마인지 상담원이 알려주게 연결해줘", "상담원 연결되나요 연결해 주세요", "수수료랑 상담 시간 알려주세요"])
def test_one_request_is_not_split(text):
    assert questions.split(text) == [(text, text)]


# 가입 방법 · 금액 · 이자 지급 방식은 상품 개요에 있다
@pytest.mark.parametrize("query, wanted", [
    ("신규가입 채널 영업점 창구 가입 가능 여부", True), ("은행 가서 가입 되나요", True), ("인터넷뱅킹으로 가입 가능한가요", True), ("최저 가입금액", True), ("일부해지 횟수 최대 몇 회 잔액 최소 금액", True),
    ("이자 지급 방식 매월 지급 만기 일시", True), ("법인 가입 가능 여부", True), ("예금자보호 한도", False), ("휴면예금 조회", False), ("중도해지 금리", False)])
def test_the_product_overview_is_added_when_the_search_missed_it(monkeypatch, query, wanted):
    monkeypatch.setattr(search, "search_terms", lambda q, **kw: {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "a", "text": "t", "source": {}}]})
    monkeypatch.setattr(search, "get_collection", lambda: type("C", (), {"get": lambda self, ids, include: {"ids": ids, "documents": ["개요"], "metadatas": [{"section": "상품 개요"}]}})())
    got = [r["chunk_id"] for r in search.with_overview(query)["results"]]
    assert got == (["a", search.OVERVIEW] if wanted else ["a"])


def test_the_other_half_of_a_split_clause_comes_along(monkeypatch):
    stored = {"x__art17__p1": "앞", "x__art17__p2": "뒤"}
    monkeypatch.setattr(search, "get_collection", lambda: type("C", (), {"get": lambda self, ids, include: {
        "ids": [i for i in ids if i in stored], "documents": [stored[i] for i in ids if i in stored], "metadatas": [{} for i in ids if i in stored]}})())
    for hit, added in (("x__art17__p1", ["x__art17__p2"]), ("x__art17__p2", ["x__art17__p1"]), ("x__art3", [])):
        monkeypatch.setattr(search, "search_terms", lambda q, **kw: {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": hit, "text": "t", "source": {}}]})
        rows = search.with_overview("도장 분실")["results"]
        assert [r["chunk_id"] for r in rows] == [hit, *added] and [r["rank"] for r in rows] == list(range(1, len(rows) + 1))


# API가 모르는 값을 비우게 한 뒤: 가입일은 넣고 만기일을 비우는 일이 있다
@pytest.mark.parametrize("texts, maturity", [
    (["2026년 11월 1일에 1000만원 1년 만기로 넣었는데 오늘 해지하면 이자 얼마예요?"], "2027-11-01"), (["2026년 11월 1일에 1000만원 6개월짜리로 넣었어요", "오늘 해지하면요?"], "2027-05-01"),
    (["2026년 11월 1일에 1000만원 넣었어요"], None), (["2026년 11월 1일에 1000만원, 1년 만기랑 2년 만기 중에 뭐가 나아요?"], None)])
def test_an_empty_maturity_is_filled_from_the_term(texts, maturity):
    got, filled = fill_missing_from_text({"start_date": "2026-11-01", "maturity_date": ""}, texts, date(2026, 12, 30))
    assert (got["maturity_date"] or None) == maturity == filled.get("maturity_date")
