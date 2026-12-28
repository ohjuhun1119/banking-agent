"""중도해지 수수료: 약관에 정한 내용이 없으므로 모델이 지어내지 않게 코드가 답한다. 있다고도 없다고도 단정하지 않는다."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g  # noqa: E402
from tests.test_questions import Echo, agent  # noqa: E402


def termination_search(q, **kw):
    return {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "early", "chunk_type": "중도해지", "text": "중도해지금리 …", "source": {"doc_title": "상품설명서", "section": "중도해지금리"}}]}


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
