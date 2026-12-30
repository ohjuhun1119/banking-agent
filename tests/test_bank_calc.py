"""다른 은행 예금의 중도해지 이자(app/tools/bank_interest.py, app/bank_calc.py). 기대 금액은 은행 표를 보고 손으로 계산했다."""
import sys
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import bank_calc as bc, bank_rates as br, graph as g  # noqa: E402
from app.tools import bank_interest as bi  # noqa: E402

DAY = "2026-12-29"


def money(bank, start, maturity, end, base=3.0, **more):
    return bi.calc(bank, 10_000_000, *map(date.fromisoformat, (start, maturity, end)), base_rate=base, **more)


@pytest.mark.parametrize("bank, start, maturity, end, rate, won", [
    ("카카오뱅크", "2026-01-01", "2027-01-01", "2026-08-01", "1.219", 70802),      # 3.0 × 70% × 212/365
    ("카카오뱅크", "2026-01-01", "2027-01-01", "2026-01-11", "0.10", 273),          # 3.0 × 10% × 10/365는 최저보다 낮다
    ("우리은행", "2026-01-01", "2027-01-01", "2026-03-01", "0.10", 1616),
    ("우리은행", "2019-01-01", "2020-01-01", "2019-03-01", "0.30", 4849),            # 2020-06-16까지 가입한 예금의 표
    ("NH농협은행", "2026-01-15", "2027-01-15", "2026-08-01", "0.900", 48821),        # 6개월/12개월, 60%
    ("신한은행", "2026-01-15", "2027-01-15", "2026-08-01", "1.050", 56958),          # 6개월/12개월, 70%
    ("케이뱅크", "2026-01-01", "2027-01-01", "2026-06-29", "0.50", 24520),           # 179일
    ("케이뱅크", "2026-01-01", "2027-01-01", "2026-06-30", "1.035", 51041),          # 180일부터 70%
    ("토스뱅크", "2026-01-01", "2027-01-01", "2026-07-01", "0.743", 36844),          # 6개월 이하는 50%
    ("토스뱅크", "2026-01-01", "2027-01-01", "2026-07-02", "1.047", 52206),          # 6개월 초과는 70%
])
def test_each_bank_follows_its_own_table(bank, start, maturity, end, rate, won):
    got = money(bank, start, maturity, end)
    assert (got["status"], got["rate_pct"], got["interest_krw"]) == ("ok", rate, won)


def test_what_cannot_be_calculated_is_said():
    assert money("카카오뱅크", "2026-01-01", "2027-01-01", "2026-08-01", None)["status"] == "need_base_rate"
    assert money("우리은행", "2017-01-01", "2020-01-01", "2019-08-01")["status"] == "need_own_rate"        # 그때의 표는 옮기지 않았다
    assert money("KB국민은행", "2026-01-01", "2027-01-01", "2026-08-01")["status"] == "need_own_rate"
    assert money("KB국민은행", "2026-01-01", "2027-01-01", "2026-08-01", own_rate=1.2)["interest_krw"] == 69698
    assert money("카카오뱅크", "2026-01-01", "2027-01-01", "2027-01-01")["status"] == "not_early_termination"
    assert {money("카카오뱅크", "2026-05-01", "2027-01-01", "2026-04-01")["status"], money("카카오뱅크", "2026-05-01", "2026-05-01", "2026-05-01")["status"],
            money("카카오뱅크", "2026-01-01", "2027-01-01", "2026-08-01", 30)["status"]} == {"invalid_input"}


class Model:
    def __init__(self):
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(content="예금 약관 안내예요.")


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setenv("FINLIFE_API_KEY", "x")
    m = Model()
    a = g.Agent(model=m, search_fn=lambda q, **k: {"status": "ok", "query": q, "results": []})

    def ask(text, session="s"):
        return a.ask(text, session, today=DAY)
    ask.model, ask.agent = m, a
    return ask


FULL = "카카오뱅크 예금 1000만원을 2026-01-01에 가입했고 만기는 2027-01-01인데 2026-08-01에 해지하면 이자가 얼마예요?"


def test_missing_values_are_asked_and_then_calculated(chat):
    first = chat("카카오뱅크 예금 지금 해지하면 이자 얼마예요?")
    assert "원금, 가입일, 만기일이 필요해요" in first["answer"]                  # '지금'은 해지일로 읽었다
    assert "기본금리가 필요해요" in chat("500만원이고 2026년 3월 2일에 가입했어요. 1년 만기예요")["answer"]
    done = chat("3.1%요")
    assert done["trace"][0]["name"] == "bank_interest" and done["trace"][0]["status"] == "ok" and "2026-12-29에 해지하면" in done["answer"]
    assert "지금 표로 계산했어요" in done["answer"] and "https://www.kakaobank.com/products/deposit" in done["answer"] and done["evidence"][0]["kind"] == "계산"
    assert chat.model.prompts == []


def test_values_can_be_changed_after_the_result(chat):
    chat(FULL)
    assert "70,802원" in chat("기본금리는 3%예요")["answer"]
    assert "141,604원" in chat("2000만원이면 이자가 얼마예요?")["answer"]
    own = chat("앱에는 중도해지 이율이 1.2%로 나와요")["answer"]
    assert "139,397원" in own and "알려 주신 이율로" in own
    assert "1.2%" not in chat("2026-09-01에 해지하면 얼마예요?")["answer"]           # 알려 준 이율은 앞의 해지일 것이다


def test_a_bank_without_a_table_needs_the_rate_from_the_app(chat):
    asked = chat(FULL.replace("카카오뱅크", "국민은행"))["answer"]
    assert "은행 앱에 나온 중도해지 이율" in asked and "https://obank.kbstar.com" in asked and "맞는 이율표를 확인하지 못해서" in asked
    assert "69,698원" in chat("1.2%")["answer"]


def test_not_knowing_the_rate_says_where_to_look(chat):
    chat(FULL)
    assert "확인할 수 있어요" in chat("잘 모르겠어요")["answer"] and chat.model.prompts == []


def test_the_table_is_shown_when_only_the_rates_are_asked(chat):
    assert "6개월 이상 ~ 9개월 미만: 기본금리 × 70%" in chat("카카오뱅크 예금 중도해지하면 이율이 어떻게 돼요?")["answer"]
    assert "확인하지 못했어요" in chat("국민은행 예금 중도해지 이율 알려줘")["answer"]


def test_another_question_leaves_the_calculation(chat):
    chat(FULL)
    assert "예금 약관 안내예요." in chat("하나은행 예금은 예금자보호 되나요?")["answer"]
    for text in ("신한은행 적금 중도해지하면 이자 얼마예요?", "신한은행 예금 일부해지하면 이자 얼마예요?"):
        assert "아직 안내해 드릴 수 없어요" in chat(text, "b")["answer"]


def test_values_said_for_another_bank_are_not_used_for_hana(chat):
    chat(FULL.replace("카카오뱅크 ", ""), "p")
    chat("카카오뱅크요", "p")                                                      # 은행을 되묻기 전에 한 말에도 표시가 붙는다
    chat("3%요", "p")
    res = chat("하나은행 예금은 2026-08-01에 해지하면 이자가 얼마예요?", "p")
    assert res["trace"][0]["name"] == "calc_interest" and res["trace"][0]["status"] == "missing_info" and res["trace"][0]["filled"] == {"termination_date": "2026-08-01"}


def test_continuing_needs_the_earlier_calculation():
    assert not bc.continues("3%요", "", {"calc": {"bank": "카카오뱅크", "values": {}, "waiting": ["base_rate"]}}, date(2026, 12, 29))
    assert not bc.continues("3%요", bc.MARK, {}, date(2026, 12, 29))
    assert br.ASK_CALC and bc.MARK in br.ASK_CALC


def test_a_word_with_man_is_not_ten_thousand_won(chat):
    chat("신한은행 예금 1000만원인데 지금 해지하면 이자 얼마예요?")
    chat("작년 4월 29일에 가입했고 만기는 내년 4월 29일이에요")                       # '만기'의 '만'을 원금 1만 원으로 읽던 것
    assert "400,438원" in chat("3.2")["answer"]


def test_now_after_the_term_is_the_termination_day(chat):
    asked = chat("국민은행 예금 1000만원 2026-03-02 가입 1년 만기 지금 해지하면 이자 얼마?")["answer"]
    assert "해지할 날" not in asked
    assert "111,698원" in chat("1.35%")["answer"]


def test_values_after_the_table_are_calculated(chat):
    chat("카뱅 예금 깨면 손해가 얼마나 커요?")
    chat("천만원, 3월 2일 가입, 6개월짜리, 7월 1일 해지")
    assert "32,686원" in chat("3.0")["answer"]


def test_a_rate_question_is_not_a_changed_value(chat):
    chat(FULL)
    assert chat("1년 만기 예금 금리 알려줘")["trace"][0]["name"] == "bank_rates"
    chat(FULL, "b")
    chat("3%요", "b")
    assert chat("1년 만기 예금 금리 알려줘", "b")["trace"][0]["name"] == "bank_rates"


def test_two_banks_are_asked_one_at_a_time(chat):
    assert "한 은행씩" in chat("신한은행이랑 카카오뱅크 예금 중도해지하면 이자 얼마예요?")["answer"]


# ---------- Gemini 리뷰에서 찾은 것 (2026-12-29) ----------
BASE = "카카오뱅크 1000만원 2026-01-01 가입 2027-01-01 만기 2026-06-01 해지 중도해지 이자 계산해줘"


def last(chat, *said):
    return [chat(t) for t in said][-1]


def test_the_base_rate_is_not_the_early_rate(chat):
    assert "29,910원" in chat("카카오뱅크 예금 중도해지 금리 기본금리 3.5%, 1000만원, 2026-01-01 가입, 2027-01-01 만기, 2026-06-01 해지 이자 계산해줘")["answer"]


@pytest.mark.parametrize("said", ["아 2년 만기예요", "우대금리 0.5% 받았어요", "약정금리 3.5%인데 기본금리는 모르겠어요"])
def test_other_numbers_are_not_the_rate_that_was_asked(chat, said):
    assert "기본금리가 필요해요" in last(chat, BASE, said)["answer"]


def test_a_rate_without_the_bonus_is_read(chat):
    assert "29,910원" in last(chat, BASE, "우대금리 빼고 3.5%요")["answer"]


def test_an_interest_amount_is_not_the_principal(chat):
    assert "29,910원" in last(chat, BASE, "기본금리 3.5%인데 이자 10만원 넘을까요?")["answer"]


def test_a_new_base_rate_replaces_the_early_rate(chat):
    assert "49,643원" in chat(BASE + " 중도해지 이율 1.2%")["answer"]
    assert "29,910원" in chat("기본금리 3.5%면 이자 얼마예요?")["answer"]


def test_a_new_question_does_not_use_the_old_dates(chat):
    again = last(chat, BASE + " 기본금리 3.5%", "우리은행 정기예금 금리 알려줘", "카카오뱅크 예금 500만원 중도해지 이자 계산해줘")["answer"]
    assert "가입일, 만기일, 해지할 날" in again


def test_the_time_left_is_not_the_term(chat):
    assert "만기일이 필요해요" in last(chat, "카카오뱅크 예금 1000만원 2026-01-01 가입 2026-05-01 해지 기본금리 3.5% 이자 계산해줘", "8개월 남았어요")["answer"]


@pytest.mark.parametrize("first, then", [
    (BASE + " 기본금리 3.5%", "하나 예금 1000만원 중도해지하면 이자 얼마예요?"), (BASE + " 기본금리 3.5%", "정기예금 1000만원 1년 만기 이자 얼마예요?"),
    ("카카오뱅크 예금 중도해지 이율 알려줘", "1000만원 정기예금 어디가 제일 높아?"), ("카카오뱅크 예금 중도해지 이율 알려줘", "앱에서 계좌가 안 보여요"),
    ("1000만원 2026-01-01 가입 2027-01-01 만기 오늘 해지하면 이자 얼마예요?", "우리은행 적금 금리 알려줘"), ("1000만원 오늘 해지하면 이자 얼마예요?", "신한은행 대출 금리 알려줘"),
    ("안녕하세요", "우리은행 정기예금 만기 해지 이자 계산해줘"), ("안녕하세요", "토스뱅크 정기예금 해지 취소 어떻게 해요?")])
def test_other_questions_are_not_taken(chat, first, then):
    res = last(chat, first, then)
    assert [t["name"] for t in res["trace"]] != ["bank_interest"] and "중도해지 이율**" not in res["answer"], res["answer"]
