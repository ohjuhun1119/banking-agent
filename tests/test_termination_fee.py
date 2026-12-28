"""중도해지 수수료: 약관에 정한 내용이 없으므로 모델이 지어내지 않게 코드가 답한다. 있다고도 없다고도 단정하지 않는다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g  # noqa: E402
from app.answer_check import claims_termination_fee, replace_fee_claims  # noqa: E402
from tests.test_questions import Echo, agent  # noqa: E402


def termination_search(q, **kw):
    return {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "early", "chunk_type": "중도해지", "text": "중도해지금리 1개월 미만 연 0.10%, 1개월 이상 ~ 3개월 미만 연 0.15%", "source": {"doc_title": "상품설명서", "section": "중도해지금리"}}]}


def ask(text):
    m = Echo()
    return g.Agent(model=m, search_fn=termination_search).ask(text, "s"), m


@pytest.mark.parametrize("text", ["중도해지 수수료가 있나요?", "해지하면 수수료 내야 해요?", "중도해지 수수료 얼마예요?", "해지 위약금 있어요?", "만기 전에 해지하면 수수료 있어요?",
                                  "하나은행 정기예금 해지 수수료 알려줘", "수수료 없이 중도해지할 수 있나요?"])
def test_the_fee_answer_comes_from_code_with_a_source(text):
    res, m = ask(text)
    assert res["answer"] == g.TERMINATION_FEE_TEXT and m.seen == [] and res["evidence"][0]["chunk_id"] == "early"


@pytest.mark.parametrize("text", ["해지하면 이자가 얼마예요?", "수수료 빼고 해지 이자 얼마예요?", "일부해지 수수료가 있나요?", "만기 해지하면 수수료 있어요?", "카드 해지 수수료가 있나요?",
                                  "신한은행 예금 중도해지 수수료 있나요?", "1000만원 해지하면 수수료 얼마예요?", "중도해지하면 이율이 어떻게 돼요?"])
def test_other_questions_are_not_taken(text):
    assert ask(text)[0]["answer"] != g.TERMINATION_FEE_TEXT


def test_without_the_clause_the_model_answers_as_before():
    a, m = agent()
    a.ask("중도해지 수수료가 있나요?", "s")
    assert m.seen


# ---------- 모델이 쓴 답의 수수료 단정 (아래 답들은 로컬 모델이 실제로 쓴 문장이다) ----------
MIXED = "해지하면 이자랑 수수료는 어떻게 돼요?"
RATES = "- 1개월 미만: 연 0.10%\n- 1개월 이상 ~ 3개월 미만: 연 0.15%"


@pytest.mark.parametrize("claim", [
    "또한 중도해지 시 수수료가 부과됩니다.", "수수료는 별도로 부과되지 않습니다.", "만기일에 해지하면 수수료가 없습니다.", "수수료는 상품별로 다를 수 있으므로, 구체적인 수수료율은 상담을 통해 확인해 보시는 것이 좋습니다.",
    "만기 전에 해지하면 해당 기간에 따라 수수료가 부과됩니다.", "『하나의 정기예금』의 중도해지 수수료는 다음과 같습니다:",
])
def test_an_unfounded_fee_claim_is_caught(claim):
    assert claims_termination_fee(claim, asked=True)


@pytest.mark.parametrize("fine", [
    g.TERMINATION_FEE_TEXT, g.FEE_TEXT, "만기 해지 수수료는 약관에서 명시되어 있지 않습니다.", "중도해지 수수료는 약관에서 확인되지 않습니다.", "거래처가 통장 재발행 등을 요청하는 경우 수수료를 받을 수 있습니다.",
    "요구가 정당한 것으로 판단될 경우, 수수료 등 계약해지와 관련한 추가 비용 부담없이 계약해지가 가능합니다.", "중도해지하면 연 0.10%의 이율을 적용해요.",
])
def test_grounded_or_honest_words_are_left_alone(fine):
    assert not claims_termination_fee(fine, asked=True)


def answer(question, *replies):
    m = Echo()
    left = list(replies)
    m.reply = lambda q: left.pop(0) if len(left) > 1 else left[0]
    return g.Agent(model=m, search_fn=termination_search).ask(question, "s"), m


def test_a_stubborn_claim_is_replaced_and_the_interest_part_survives():
    bad = f"예금 이율은 이래요:\n{RATES}\n\n중도해지하면 이율이 낮아집니다. 또한 수수료가 부과됩니다."
    res, _ = answer(MIXED, "예금 안내", bad)
    assert res["answer"].startswith(g.TERMINATION_FEE_TEXT) and "부과됩니다" not in res["answer"]
    assert RATES in res["answer"] and "이율이 낮아집니다." in res["answer"] and res["rejected_replies"][0]["problem"] == "fee"


def test_a_corrected_answer_is_kept_and_a_silent_one_gets_the_notice():
    bad, honest = "중도해지하면 수수료가 부과됩니다.", "약관에서 중도해지 수수료를 정한 내용은 찾지 못했어요. 이율은 낮아져요."
    assert answer(MIXED, "예금 안내", bad, honest)[0]["answer"] == honest
    assert answer(MIXED, "예금 안내", bad, "중도해지 이율은 낮아져요.")[0]["answer"].startswith(g.TERMINATION_FEE_TEXT)


def test_a_rate_table_called_a_fee_is_not_kept():
    assert replace_fee_claims(f"중도해지 수수료는 다음과 같습니다:\n\n{RATES}", g.TERMINATION_FEE_TEXT, True) == g.TERMINATION_FEE_TEXT


def test_saying_the_fee_is_not_in_the_terms_is_not_sent_back():
    honest = "중도해지 수수료는 약관에서 확인되지 않습니다. 이율은 낮아져요."
    assert answer(MIXED, "예금 안내", honest)[0]["answer"] == honest


# ---------- 가입한 지 N개월 + 수수료 (로컬 모델이 도구 호출을 글로 써서 예금 질문이 거절됐다) ----------
SYNTAX = 'calc_interest {"start_date": "2026-12-28", "termination_date": "2026-09-28"}'


@pytest.mark.parametrize("text", ["가입한 지 3개월인데 해지하면 수수료랑 금리가 어떻게 돼요?", "가입한 지 8개월 됐는데 해지하면 수수료하고 이율이 어떻게 되나요?"])
def test_the_rate_lookup_also_answers_the_fee(text):
    res, m = ask(text)
    assert m.seen == [] and res["trace"][0]["name"] == "lookup_termination_rate" and res["answer"].endswith(g.FEE_NOTE)


def test_the_rate_lookup_says_nothing_about_a_fee_nobody_asked():
    assert "수수료" not in ask("가입한 지 3개월인데 해지하면 금리가 어떻게 돼요?")[0]["answer"]


def test_a_tool_call_written_as_text_is_retried_not_declined():
    res, _ = answer("중도해지하면 어떻게 돼요?", SYNTAX, "중도해지하면 이율이 낮아져요.")
    assert res["answer"] == "중도해지하면 이율이 낮아져요." and res["rejected_replies"][0]["problem"] == "syntax"
    res, _ = answer("중도해지하면 어떻게 돼요?", SYNTAX)                  # 계속 글로 써도 사용자에게 보이지 않고 딴소리로 거절하지도 않는다
    assert res["stop_reason"] != "out_of_scope" and "calc_interest" not in res["answer"]


@pytest.mark.parametrize("text", ["가입한 지 두 달인데 해지하면 위약금이랑 이자가 어떻게 돼요?", "가입한 지 두 달 됐는데 해지하면 이자는 어떻게 되나요?", "넣은 지 2개월인데 지금 해지하면 이자 어떻게 되죠?"])
def test_how_the_interest_turns_out_is_answered_by_the_lookup(text):
    """로컬 모델은 두 달을 3~6개월 구간으로 읽어 0.20%라고 답했다."""
    res, m = ask(text)
    assert m.seen == [] and "0.15%" in res["answer"] and "0.20%" not in res["answer"]
    assert res["answer"].endswith(g.FEE_NOTE) is ("위약금" in text)


@pytest.mark.parametrize("text", ["가입한 지 두 달인데 해지하면 이자 얼마예요?", "가입한 지 두 달인데 해지하면 이자 계산은 어떻게 해요?", "가입한 지 두 달인데 해지하면 이자에서 세금 떼나요?",
                                  "가입한 지 두 달인데 해지하면 이자도 받을 수 있나요?", "가입한 지 두 달인데 해지하면 이자는 언제 들어와요?", "만기까지 두 달 남았는데 해지하면 이자가 어떻게 돼요?",
                                  "가입한 지 두 달인데 다음 달에 해지하면 이자가 어떻게 돼요?"])
def test_other_interest_questions_do_not_use_the_lookup(text):
    assert g.lookup_args(text) is None
