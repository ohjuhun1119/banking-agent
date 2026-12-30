"""모델이 근거 없는 세율을 덧붙이면 그 문장만 지우고 맞게 계산한 이자는 살린다 (아래 답은 Qwen4가 실제로 쓴 것을 줄인 글이다)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g  # noqa: E402
from app.answer_check import drop_tax_rates  # noqa: E402

CALC = "예상 이자는 **1,849원**입니다.\n*   **이율:** 연 0.150%"
SEEN = ["세전 이자 1,849원, 중도해지금리 연 0.150%"]


@pytest.mark.parametrize("tax", [
    "*   위 금액은 세전 이자이며, 이자소득세(15.4%)를 제하고나면 실제 수령 금액은 더 적을 수 있습니다.",
    "- 위 금액은 **세전** 이자이며, 이자소득세 및 지방소득세(각 0.15%, 합계 0.3%)가 공제된 **세후 금액**과는 차이가 있습니다.",
])
def test_only_the_tax_rate_sentence_is_removed(tax):
    assert drop_tax_rates(f"{CALC}\n{tax}\n더 궁금한 점이 있으시면 말씀해 주세요.", SEEN) == f"{CALC}\n더 궁금한 점이 있으시면 말씀해 주세요."


@pytest.mark.parametrize("text, seen", [
    (f"{CALC}\n세전 금액이며 세금은 빼지 않았습니다.", SEEN),
    ("말씀하신 이자소득세 15.4%는 계산하지 않아요.", ["이자소득세 15.4% 떼면 얼마예요?"]),
    ("세전 1,849원에서 이자소득세 15.4%를 떼면 1,564원입니다.", SEEN),      # 금액이 함께 있으면 지우지 않고 뒤의 점검에 맡긴다
    ("이 예금은 연 9.9%입니다.", SEEN),
])
def test_other_sentences_are_left_alone(text, seen):
    assert drop_tax_rates(text, seen) == text


def test_the_answer_is_kept_with_the_clause_about_tax():
    from tests.test_questions import Echo

    class Tax(Echo):
        def invoke(self, msgs, *a, **k):
            super().invoke(msgs, *a, **k)
            return g.AIMessage(content="중도해지하면 1개월 미만은 연 0.10%예요. 이자소득세(15.4%)를 떼면 더 적어요.")
    search = lambda q, **kw: {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "early", "chunk_type": "중도해지", "text": "중도해지금리 1개월 미만 연 0.10%", "source": {"doc_title": "상품설명서", "section": "중도해지금리"}}]}  # noqa: E731
    res = g.Agent(model=Tax(), search_fn=search).ask("중도해지하면 이자가 어떻게 돼요?", "s")
    assert res["answer"] == "중도해지하면 1개월 미만은 연 0.10%예요.\n\n" + g.WITHHOLDING_TEXT and res["rejected_replies"] == []
