"""새 문항 50개에서 세 API 모델이 모두 틀린 문제와 '1년을 365일로' (2026-12-30). 모델이 아니라 코드가 막던 것이다."""
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g, questions  # noqa: E402
from app.answer_check import ungrounded_terms  # noqa: E402
from app.slots import message_slots  # noqa: E402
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
