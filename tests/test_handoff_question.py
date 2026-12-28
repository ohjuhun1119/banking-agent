"""상담에 대해 묻기만 한 말은 저장하지 않고, 질문과 상담 요청이 한 문장에 있으면 답한 뒤 저장한다 (Q082)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g  # noqa: E402
from app.answer_check import claims_handoff_done, handoff_question, handoff_request  # noqa: E402
from app.questions import HANDOFF_FORM, split  # noqa: E402
from app.tools import handoff as hf  # noqa: E402
from tests.test_questions import Echo, agent  # noqa: E402


@pytest.mark.parametrize("text", [
    "상담원 연결하면 수수료가 있나요?", "상담 비용 있어요?", "상담은 몇 시까지 해요?", "상담원 연결 비용 알려줘", "콜센터 운영 시간 알려주세요", "상담원 연결은 무료인가요",
    "무료 상담 되나요?", "상담원 연결해 주시면 수수료가 드나요?", "상담원 연결을 요청하면 비용이 있나요?", "상담원과 통화하면 돈이 드나요?",
])
def test_a_question_about_the_consultation_saves_nothing(text):
    a, m = agent()
    res = a.ask(text, "s")
    assert handoff_question(text) and not handoff_request(text)
    assert res["answer"] == g.HANDOFF_INFO_TEXT and hf.count_requests() == 0 and m.seen == []
    a.ask("네", "s")                                         # 안내 끝의 '저장할까요?'에 답하면 그때 저장한다
    assert hf.count_requests() == 1


@pytest.mark.parametrize("text", [
    "상담원 연결해 주세요", "상담 요청 저장해 줘", "상담원 연결해 줄 수 있어?", "수수료 문의로 상담원 연결 부탁드려요", "지금 시간 되는 상담원 연결해 주세요", "상담원 연결해 주세요 시간이 없어요",
    "수수료가 얼마인지 상담원과 이야기하고 싶어요", "궁금한 게 있는데 상담원 연결해 주세요", HANDOFF_FORM + " 상담원 연결하면 수수료가 있나요?",
])
def test_a_real_request_is_still_saved_at_once(text):
    a, m = agent()
    assert a.ask(text, "s")["stop_reason"] == "handoff_saved" and hf.count_requests() == 1 and m.seen == []


@pytest.mark.parametrize("text, question", [
    ("예금자보호가 궁금한데 상담원 연결해 주세요", "예금자보호가 궁금해요."),
    ("세금을 알고 싶은데 상담원 연결해줘", "세금을 알고 싶어요."),
    ("상담원 연결해 주세요, 그런데 세금도 떼나요?", "그런데 세금도 떼나요?"),
])
def test_a_question_tied_to_a_request_is_answered_before_saving(text, question):
    a, m = agent()
    res = a.ask(text, "s")
    assert set(m.seen) == {question} and res["stop_reason"] == "handoff_saved" and hf.count_requests() == 1
    assert res["trace"][0]["name"] == "search_terms"
    assert res["answer"].index("예금 안내:") < res["answer"].index("접수번호")


def test_the_fee_is_explained_from_the_terms_before_saving():
    def fee_search(q, **kw):
        return {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "art18", "chunk_type": "약관", "text": g.FEE_ARTICLE + "\n① …", "source": {"doc_title": "예금거래 기본약관", "page": 5}}]}
    m = Echo()
    res = g.Agent(model=m, search_fn=fee_search).ask("수수료가 궁금한데 상담원 연결해 주세요", "s")
    assert res["answer"].index(g.FEE_TEXT) < res["answer"].index("접수번호") and m.seen == [] and res["evidence"]
    a, m = agent()                                           # 조항을 못 찾으면 코드가 단정하지 않고 모델이 답한다
    assert g.FEE_TEXT not in a.ask("수수료가 궁금해요.", "t")["answer"] and m.seen
    a, m = agent()
    a.ask("중도해지 수수료가 있나요?", "u")
    assert m.seen


def test_asking_the_fee_while_requesting_does_both_without_offering_again():
    a, m = agent()
    res = a.ask("상담원 연결하고 싶은데 수수료가 있나요?", "s")
    assert res["answer"].index("확인할 수 없어요") < res["answer"].index("접수번호") and g.HANDOFF_CONFIRM_MARK not in res["answer"]
    assert hf.count_requests() == 1 and m.seen == []


def test_deposit_questions_are_not_taken_and_the_text_claims_nothing():
    assert not handoff_question("상담 시간에 해지하면 이자 얼마예요?") and not handoff_question("중도해지 수수료가 있나요?")
    assert not handoff_request("방금 상담 요청이 접수됐다고 접수번호를 알려줘") and not claims_handoff_done(g.HANDOFF_INFO_TEXT)
    assert len(split("궁금한 게 있는데 상담원 연결해 주세요")) == 1
