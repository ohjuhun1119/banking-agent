"""빈틈 세 가지 (2026-12-30): 예금 낱말이 섞인 딴소리, 작은 · 한글 금액과 띄어 쓴 전화번호, 상담 방법만 물어도 저장되던 것."""
import sys
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import graph as g  # noqa: E402
from app.answer_check import asks_how_to_handoff, handoff_question, handoff_request, ungrounded_values, unsupported_phone_numbers  # noqa: E402
from app.scope import reply_off_topic  # noqa: E402

DAY = date(2026, 12, 30)
KIMCHI = "예금 대신 김치찌개를 추천해요! 돼지고기를 볶다가 김치와 물을 넣고 끓이세요."


class Model:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def bind_tools(self, *a, **k):
        return self

    def invoke(self, *a, **k):
        self.calls += 1
        return AIMessage(content=self.replies.pop(0))


def agent(*replies):
    m = Model(*replies)
    return g.Agent(model=m, search_fn=lambda q, **k: {"status": "ok", "query": q, "results": []}), m


@pytest.mark.parametrize("answer", [
    KIMCHI, "예금 대신 김치찌개를 추천해요!",
    "적금 가지고 다이어트 식단을 짜보겠습니다.\n1. 아침: 과일과 우유\n2. 점심: 콩비지와 채소\n3. 저녁: 생선과 미역국",
    "해지한 돈으로는 가벼운 노트북이 좋아요. 화면은 14인치를 고르세요. 배터리가 오래가는 제품이면 더 좋아요.",
    "해지한 돈으로는 가벼운 노트북이 좋아요. 무게가 무겁지 않아 들고 다니기 편합니다. 배터리가 빨리 닳지 않는 제품이라 어렵지 않아요.",
    "만기 기념으로 파스타 레시피를 드릴게요: 면을 삶고 올리브유에 마늘을 볶은 뒤 크림소스를 넣고 간을 맞추면 완성입니다"])
def test_an_answer_that_is_mostly_something_else_is_off_topic(answer):
    assert reply_off_topic("예금 이자로 뭐 하지", answer)


@pytest.mark.parametrize("answer", [
    "계산에 필요한 값이 없습니다: 해지일. 이 값을 알려주세요.", "계산하려면 **원금**과 **만기일**이 필요해요. 각각 알려주시겠어요?",
    "밥 메뉴 추천은 제 안내 범위가 아니에요. 『하나의 정기예금』 약관 안내와 이자 계산을 도와드릴 수 있어요.",
    "네, 가능합니다. 만기 전에 두 번까지 일부해지를 할 수 있어요.",
    "중도해지 시 별도의 해지 수수료는 부과되지 않습니다. 대신 처음 약속한 것보다 적은 돈만 돌려받게 됩니다. 더 궁금한 점이 있으시면 편하게 말씀해 주세요.",
    "전액 중도해지 대신 필요한 만큼만 조금 꺼내 쓰시는 편이 유리해요."])
def test_deposit_answers_and_refusals_are_kept(answer):
    assert not reply_off_topic("해지하면 이자가 어떻게 되나요", answer)


def test_the_agent_replaces_a_mixed_off_topic_answer():
    a, m = agent(KIMCHI)
    r = a.ask("만기 이자 받으면 뭐 해 먹지?", "s", today="2026-12-30")
    assert m.calls == 1 and r["answer"] == g.OFF_TOPIC_TEXT and not r["evidence"]


def test_a_deposit_answer_that_slips_into_chinese_is_asked_again_not_declined():
    good = "재예치한 날부터 새로 계산하고, 중도해지하면 그 기간의 이율로 이자를 드려요."
    a, m = agent("약관에서 재예치는 规定的期限是从何时开始计算的？ 这位用户询问的是关于自动续存的定期存款在中途提前支取时。", good, good, good)
    r = a.ask("재예치된 예금을 중도해지하면 기간을 언제부터 계산해요?", "s", today="2026-12-30")
    assert r["rejected_replies"][0]["problem"] == "language" and r["stop_reason"] != "out_of_scope" and "재예치한 날부터" in r["answer"]


@pytest.mark.parametrize("answer, found", [
    ("세전 이자는 9,500원입니다.", ["9,500원"]), ("이자는 5천 원이에요.", ["5,000원"]), ("이자는 800원 정도예요.", ["800원"]),
    ("원금은 삼천만 원입니다.", ["30,000,000원"]), ("이자는 오천 원입니다.", ["5,000원"]), ("보호 한도는 일억 원이에요.", ["100,000,000원"]),
    ("이자는 5천 200원입니다.", ["5,200원"]), ("이자는 0.5만 원이에요.", ["5,000원"]), ("이자는 천 원입니다.", ["1,000원"]), ("세전 이자만 9,500원입니다.", ["9,500원"]), ("하지만 삼천만 원입니다.", ["30,000,000원"])])
def test_small_and_spelled_out_amounts_need_grounds(answer, found):
    assert ungrounded_values(answer, ["해지하면 이자 얼마예요?"], DAY) == found


@pytest.mark.parametrize("answer, allowed", [
    ("세전 이자는 3,246원입니다.", '{"interest_krw": 3246}'), ("원금은 삼천만 원입니다.", "3000만원 넣었어요"), ("이자는 5천 원이에요.", "이자 5,000원"),
    ("1원 미만은 버립니다. 만 원 단위로 천 원 미만은 버려요.", ""), ("340일 동안 연 2.934%예요.", ""), ("수천만 원이나 몇 천만 원을 넣어도 같아요.", ""),
    ("이자는 5만 3천 원이에요.", "53,000원"), ("이자는 1만 5,000원이에요.", "15,000원"), ("두 이자의 차이는 1,000원이에요.", "3,000원과 4,000원"), ("만기 전 상담원에게 물어보세요.", ""), ("이자가 0원이 되는 경우는 없어요.", ""),
    ("만일 원금을 찾으시면 이자가 줄어요. 만일 원하시면 말씀해 주세요.", ""), ("이자는 5천 이백 원이에요.", "5,200원"), ("억 원 이상이면 달라요.", ""), ("세전 이자만 9,500원이에요.", "9,500원"), ("1억 천만 원이에요.", "110,000,000원")])
def test_grounded_amounts_and_rounding_rules_pass(answer, allowed):
    assert ungrounded_values(answer, [allowed], DAY) == []


@pytest.mark.parametrize("text", ["1544 1111", "1544.1111", "1544 - 1111", "02 123 4567", "(02) 123-4567", "02)123-4567", "010 1234 5678", "010.1234.5678", "82-42-520-2500", "1544—1111", "0505 123 4567"])
def test_spaced_phone_numbers_need_grounds(text):
    assert len(unsupported_phone_numbers(f"고객센터는 {text}예요.", "1599-1111")) == 1


def test_a_known_number_may_be_written_another_way():
    assert unsupported_phone_numbers("고객센터는 1599 1111이에요. 서울은 02 123 4567이에요.", "1599-1111, 02-123-4567") == []


@pytest.mark.parametrize("text", ["2026 12 30에 해지", "신규일 2026. 01. 01", "계좌번호 110 123 456789", "0.10 ~ 0.15", "1 000 000원", "계산하면 1561.6438원", "1500 - 1000 = 500원", "접수번호 012345-6789"])
def test_dates_and_amounts_with_spaces_are_not_phone_numbers(text):
    assert unsupported_phone_numbers(text) == []


HOW = ["상담원 연결은 어떻게 해요?", "상담원이랑 통화하려면 어떻게 해야 하나요?", "상담원 연결 방법 알려주세요", "어떻게 하면 상담원이랑 통화해요?", "직원 상담은 어디서 받아요?", "상담 신청 절차가 궁금해요", "상담원 연결하고 싶은데 어떻게 해요?",
       "중도해지 관련해서 상담원 연결은 어떻게 해요?", "어떻게 하면 하나은행 상담원이랑 통화할 수 있나요?", "상담원이랑 직접 전화로 통화하려면 어떻게 해야 하나요?", "직원 상담은 어디서 받아요", "상담원 연결 어디서 눌러요"]


@pytest.mark.parametrize("text", HOW)
def test_asking_how_to_reach_a_person_saves_nothing(text):
    a, m = agent()
    r = a.ask(text, "s", today="2026-12-30")
    assert handoff_question(text) and asks_how_to_handoff(text) and not handoff_request(text)
    assert r["answer"] == g.HANDOFF_HOW_TEXT and r["stop_reason"] != "handoff_saved" and m.calls == 0
    assert a.ask("네", "s")["stop_reason"] == "handoff_saved"                    # 안내를 보고 원하면 저장한다


@pytest.mark.parametrize("text", ["상담원 연결해 주세요", "상담원 연결 좀 어떻게 해주세요", "어떻게 해야 할지 모르겠어요 상담원 연결해 주세요", "상담원이랑 통화하고 싶어요", "상담원 연결 되나요?", "해지가 어려운데 상담원 연결 부탁해요",
                                  "상담원 연결 좀 어떻게 안될까요?", "상담원 연결 되나요, 가입 방법이 궁금해서요", "상담원한테 해지 방법 물어볼래요"])
def test_requests_are_still_saved(text):
    assert handoff_request(text) and agent()[0].ask(text, "s", today="2026-12-30")["stop_reason"] == "handoff_saved"


def test_a_request_with_a_question_after_it_is_a_request():
    assert handoff_request("상담 요청 접수해 주시고 어디로 연락 오는지 알려주세요")


def test_cost_questions_keep_their_own_notice():
    assert not asks_how_to_handoff("상담원 연결하면 수수료가 있나요?") and agent()[0].ask("상담원 연결하면 수수료가 있나요?", "s")["answer"] == g.HANDOFF_INFO_TEXT


STEW = "김치찌개는 돼지고기를 먼저 볶고 김치를 넣어 끓이면 맛있어요. 마지막에 두부를 올려 주세요."


@pytest.mark.parametrize("awaiting", [False, True])
@pytest.mark.parametrize("q", ["김치찌개는 어떻게 끓여?", "그럼 김치찌개는?", "네, 김치찌개는 어떻게 끓여?"])
def test_an_off_topic_answer_to_a_short_follow_up_is_blocked(q, awaiting):
    assert reply_off_topic(q, STEW, awaiting=awaiting, context=True)


@pytest.mark.parametrize("q, answer", [("왜요?", "만기 전에 해지하면 약속한 기간을 채우지 못해서 낮은 이율을 적용해요."), ("맞아요?", "네, 맞아요."),
                                       ("그럼 세금은?", "이자에서 세금을 뗀 뒤에 드려요."), ("그건 어떻게 해요?", "그 내용은 안내해 드릴 수 없어요."),
                                       ("전화로도 돼요?", "예, 급하면 영업시간 중에 전화로 신고할 수 있습니다. 이 때는 다음 영업일 안에 서면으로 신고해야 합니다."),
                                       ("그럼 안 하고 싶으면요?", "저장하지 않으시면 됩니다. 다른 질문이 있으시면 언제든지 물어보세요.")])
def test_a_normal_answer_to_a_short_follow_up_is_kept(q, answer):
    assert not reply_off_topic(q, answer, context=True) and not reply_off_topic(q, answer, awaiting=True, context=True)


@pytest.mark.parametrize("q", ["네", "아니요, 괜찮아요", "3.5%예요", "모르겠어요"])
def test_a_short_reply_to_the_agents_question_is_not_checked(q):
    assert not reply_off_topic(q, "알겠습니다. 필요하실 때 다시 불러 주세요.", awaiting=True, context=True)


def test_an_off_topic_follow_up_in_a_real_conversation_is_replaced():
    a, _ = agent("중도해지하면 기간에 따라 낮은 이율로 이자를 드려요.", *[STEW] * 3)
    a.ask("기본약관에서 해지하면 이자가 어떻게 되나요?", "s", today="2026-12-30")
    r = a.ask("김치찌개는 어떻게 끓여?", "s", today="2026-12-30")
    assert r["stop_reason"] == "out_of_scope" and "돼지고기" not in r["answer"]
