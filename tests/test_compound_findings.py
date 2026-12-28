"""복합 질문 40문항에서 찾은 문제 (2026-12-28): 맞는 답을 버리거나 예금 질문을 거절하던 것."""
import json
import sys
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g  # noqa: E402
from app.answer_check import ungrounded_terms, ungrounded_values  # noqa: E402
from app.questions import split  # noqa: E402
from app.scope import off_topic, reply_off_topic  # noqa: E402
from tests.test_questions import Echo  # noqa: E402

DAY = date(2026, 12, 28)
TERMS = ["1개월 이내: 기본금리 ½, 1개월 초과: 기본금리 ¼"]
MONEY = ["원금 15,000,000원 중 1450만원", "이자 18,191원", "이자 4,356원"]


@pytest.mark.parametrize("answer", ["1개월 이내는 기본금리의 1/2, 1개월 초과는 1/4입니다.", "| 1개월 이내 | **1/2** |", "½ (50%), ¼ (25%)"])
def test_a_fraction_from_the_terms_is_not_a_date_or_a_made_up_percentage(answer):
    assert ungrounded_values(answer, TERMS, DAY) == [] and ungrounded_terms(answer, TERMS) == []


def test_a_fraction_nobody_mentioned_and_real_dates_are_still_caught():
    assert ungrounded_values("기본금리의 1/2입니다.", ["약관 본문"], DAY) and ungrounded_terms("50%", ["약관 본문"]) == ["50%"]
    assert ungrounded_values("신규일은 2026-01-02입니다.", TERMS, DAY) == ["2026-01-02"] and ungrounded_values("1월 2일에 가입하셨어요.", TERMS, DAY) == ["1월 2일"]


@pytest.mark.parametrize("answer", ["A 예금이 13,835원 더 많아요.", "1,450만 원을 빼면 50만 원이 남아요.", "두 이자를 합치면 22,547원이에요."])
def test_a_sum_or_difference_of_known_amounts_is_grounded(answer):
    assert ungrounded_values(answer, MONEY, DAY) == []


@pytest.mark.parametrize("answer", ["원금은 50만 원입니다.", "차이는 77,777원이에요.", "이자는 13,835원입니다."])
def test_an_amount_that_is_not_said_to_be_derived_is_still_caught(answer):
    assert ungrounded_values(answer, MONEY, DAY)


@pytest.mark.parametrize("q", ["압류되면 어떻게 되나요?", "잔액증명서 떼면 그날 출금돼요?", "휴면이 되면 어디서 찾아요?", "해지 대신 담보대출도 되나요?", "해지하지 말고 예금담보대출 받을 수 있어요?",
                               "담보대출도 되나요?", "담보대출은 가능해요?"])
def test_deposit_questions_are_not_refused(q):
    assert not g.out_of_scope(q) and not off_topic(q)


@pytest.mark.parametrize("q", ["해지 대신 주택담보대출 금리 알려줘", "정기예금 말고 대출 금리 알려줘", "아파트 담보대출 되나요?", "주택담보대출도 받을 수 있어요?", "담보대출 금리 얼마예요?", "해지하고 주식 추천해줘 말고 점심 메뉴 추천해줘"])
def test_other_products_and_small_talk_are_still_refused(q):
    assert g.out_of_scope(q) or off_topic(q)


def test_an_answer_about_the_contract_period_is_not_off_topic():
    assert not reply_off_topic("기간은 얼마부터 얼마까지 돼요?", "계약기간은 1개월 이상 5년 이내예요.")
    assert not reply_off_topic("잔액증명서를 뗀 날에도 돈을 뺄 수 있나요?", "발급 당일에는 잔액을 바꿀 수 없어요.")
    assert reply_off_topic("기간은 얼마부터 얼마까지 돼요?", "여행은 3일이 좋아요.")


def test_an_opening_line_is_not_a_question():
    assert [a for _, a in split("아래 세 가지가 궁금해요.\n1. 세금 떼나요?\n2. 예금자보호 되나요?\n3. 재예치 되나요?")] == ["세금 떼나요?", "예금자보호 되나요?", "재예치 되나요?"]


def test_every_part_of_a_long_question_reaches_the_model():
    a = g.Agent(model=(m := Echo()), search_fn=lambda q, **kw: {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "x", "chunk_type": "기타", "text": "예금 약관", "source": {"doc_title": "약관", "page": 1}}]})
    res = a.ask("예금자보호는 얼마까지예요? 일부해지는 몇 번까지 돼요? 담보대출도 되나요? 압류되면 어떻게 돼요?", "s")
    assert g.OUT_OF_SCOPE_TEXT not in res["answer"] and g.OFF_TOPIC_TEXT not in res["answer"] and len(set(m.seen)) == 4


def result(*ids):
    return json.dumps({"status": "ok", "results": [{"chunk_id": i, "text": f"{i} 본문 " * 50} for i in ids]}, ensure_ascii=False)


def test_a_clause_found_twice_is_sent_once():
    calls = [AIMessage(content="", tool_calls=[{"name": "search_terms", "args": {"query": str(n)}, "id": str(n)}]) for n in (1, 2)]
    msgs = [HumanMessage("질문"), calls[0], ToolMessage(result("a", "b"), tool_call_id="1", name="search_terms"), calls[1], ToolMessage(result("b", "c"), tool_call_id="2", name="search_terms")]
    sent = g.prompt_messages({"messages": msgs})
    assert "a 본문" in sent[3].content and "b 본문" in sent[3].content and "b 본문" not in sent[5].content and "c 본문" in sent[5].content
    assert "b 본문" in msgs[4].content                                       # 저장된 결과와 점검에 쓰는 글은 그대로다


@pytest.mark.parametrize("q, widened", [("만기 지나고 오래 안 찾으면 어떻게 돼요?", True), ("예금을 몇 년 방치하면요?", True), ("만기 후 이자율은 어떻게 돼요?", False)])
def test_money_left_for_years_also_searches_dormant_deposits(q, widened):
    seen = []

    def search(query, **kw):
        seen.append(query)
        return {"status": "ok", "query": query, "results": [{"rank": 1, "chunk_id": "x", "chunk_type": "기타", "text": "예금 약관", "source": {"doc_title": "약관", "page": 1}}]}
    g.Agent(model=Echo(), search_fn=search).ask(q, "s")
    assert seen and ("휴면예금" in seen[0]) is widened
