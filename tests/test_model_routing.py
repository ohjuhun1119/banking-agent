"""모델 나눠 쓰기 (2026-12-31): 질문 하나는 내가 띄운 모델(Qwen4)이 먼저 답하고, 점검이나 대조에 걸리거나 질문이 여러 개면 API 모델이 답한다."""
import json
import sys
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "rag")]
from app import answer_cache as ac, answer_check, answer_judge, graph as g, llm_metrics, local_model, progress, questions, scope, web_answer  # noqa: E402
from tests import test_graph as tg  # noqa: E402

LOCAL, API = "예금은 원금과 이자를 합해 보호돼요.", "예금은 예금자보호법에 따라 원금과 이자를 합해 보호됩니다."
Q, DAY = "예금자보호는 이자도 되나요?", "2026-12-31"


class Pair:
    """local_model.LocalFirst처럼 움직이는 가짜: api_only 안에서는 API 모델이 답한다."""
    def __init__(self, local=LOCAL, api=API):
        self.said, self.by = {"local": local, "api": api}, []
        self.first = local_model.LocalFirst(self._one("local"), self._one("api"), lambda: True)

    def _one(self, who):
        class One:
            def invoke(_, msgs):
                self.by.append(who)
                last = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
                if any(isinstance(m, ToolMessage) for m in msgs[last:]):
                    return AIMessage(content=self.said[who])
                return AIMessage(content="", tool_calls=[{"name": "search_terms", "args": {"query": "예금자보호"}, "id": f"c{len(self.by)}"}])
        return One()

    def invoke(self, msgs):
        return self.first.invoke(msgs)


@pytest.fixture
def judge(monkeypatch):
    asked, says = [], [None]

    def problem(question, answer, material, model=None):
        asked.append((question, answer, material))
        if isinstance(says[0], Exception):
            raise says[0]
        return says[0]
    monkeypatch.setattr(answer_judge, "problem", problem)
    monkeypatch.setattr(ac, "_vector", lambda text: [1.0])
    monkeypatch.setattr(ac, "_saved", [])
    monkeypatch.setenv("ANSWER_CACHE", "1")
    return asked, says


def run(pair, q=Q, session="s"):
    return g.Agent(model=pair, search_fn=tg.rule_search()).ask(q, session, DAY)


def test_a_good_local_answer_is_checked_shown_and_saved(judge):
    pair, asked = Pair(), judge[0]
    res = run(pair)
    assert res["answer"] == LOCAL and pair.by == ["local", "local"] and res["rejected_replies"] == []
    assert asked == [(Q, LOCAL, "본문 A\n\n본문 R")] and [r["answer"] for r in ac._saved] == [LOCAL]


def test_an_answer_that_does_not_match_the_terms_is_rewritten_by_the_api(judge):
    judge[1][0] = "이자는 보호되지 않는다고 했다"
    pair = Pair()
    res = run(pair)
    assert res["answer"] == API and pair.by == ["local", "local", "api"] and res["model_calls"] == 3 and len(res["llm"]) == 3
    assert [(r["problem"], r["by"]) for r in res["rejected_replies"]] == [("mismatch", "local")] and [r["answer"] for r in ac._saved] == [API]


@pytest.mark.parametrize("bad", ["예금 이자는 5,555,000원이에요.", "예금 답변은 中途解约입니다.", "김치찌개는 돼지고기를 볶고 두부를 넣어 끓이면 맛있어요."])
def test_an_answer_the_code_refuses_goes_straight_to_the_api(judge, bad):
    pair = Pair(local=bad)
    res = run(pair)
    assert res["answer"] == API and pair.by == ["local", "local", "api"] and judge[0] == [] and res["stop_reason"] is None


def test_the_api_answer_is_still_checked_by_the_code(judge):
    pair = Pair(local="예금 이자는 5,555,000원이에요.", api="예금 이자는 7,777,000원이에요.")
    res = run(pair)
    assert "7,777,000" not in res["answer"] and pair.by == ["local", "local", "api", "api"] and ac._saved == []


def test_when_the_check_fails_to_run_the_answer_is_shown_but_not_saved(judge):
    judge[1][0] = RuntimeError("끊김")
    res = run(Pair())
    assert res["answer"] == LOCAL and ac._saved == [] and res["rejected_replies"][0]["problem"] == "unchecked"


def test_several_questions_go_to_the_api_and_the_next_single_one_does_not(judge):
    pair = Pair()
    a = g.Agent(model=pair, search_fn=tg.rule_search())
    a.ask("예금자보호는 이자도 되나요? 그리고 만기가 휴일이면 어떻게 돼요?", "s", DAY)
    assert set(pair.by) == {"api"} and judge[0] == []
    a.ask("재예치하면 예금 금리는 어떻게 돼요?", "s", DAY)
    assert pair.by[-1] == "local"


def test_an_api_only_setup_never_asks_for_the_check(judge):
    class Api:
        invoke = Pair()._one("api").invoke
    assert run(Api())["answer"] == API and judge[0] == []


def test_the_screen_keeps_the_answer_while_it_is_checked(judge):
    judge[1][0], seen = "틀림", []
    token = progress.listener.set(lambda name, data: seen.append((name, data)))
    try:
        run(Pair())
    finally:
        progress.listener.reset(token)
    at = [n for n, _ in seen].index("draft")
    assert seen[at][1]["text"] == LOCAL and seen[at + 1] == ("status", {"text": progress.STEPS["correct"][0], "done": progress.STEPS["correct"][1]})


class Judge:
    def __init__(self, says):
        self.says = says

    def invoke(self, msgs):
        return AIMessage(content=self.says)


@pytest.mark.parametrize("says, bad", [("물음: a\n자료: b\n어긋남: 없음\n판정: 통과", False), ("어긋남: 반대로 말했다\n판정: 다시", True), ("어긋남: 없음  \n판정: 다시", False), ("", True), ("판정: 통과 판정: 다시", True)])
def test_reading_the_verdict(says, bad):
    assert bool(answer_judge.problem("질문", "답", "자료", Judge(says))) is bad


WEB = [{"title": "상품안내", "url": "https://bank.shinhan.com/a", "text": "신용대출은 재직증명서가 필요합니다.", "date": "2026-01-01"}]


@pytest.mark.parametrize("why, answer, calls, saved", [(None, "재직증명서가 필요해요 [자료 1].", 2, True), ("서류가 다르다", "재직증명서를 내야 해요 [자료 1].", 3, True), (RuntimeError("끊김"), None, 2, False)])
def test_web_answers(judge, monkeypatch, why, answer, calls, saved):
    judge[1][0] = why
    by = []

    class One:
        def __init__(self, who): self.who = who

        def invoke(self, msgs):
            by.append(self.who)
            if any(isinstance(m, ToolMessage) for m in msgs):
                return AIMessage(content="재직증명서가 필요해요 [자료 1]." if self.who == "local" else "재직증명서를 내야 해요 [자료 1].")
            return AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "신용대출 서류"}, "id": "c"}])
    monkeypatch.setattr(web_answer.w, "web_search", lambda *a, **k: {"status": "ok", "results": [dict(WEB[0])]})
    out = web_answer.answer({"bank": "신한은행", "question": "신용대출 서류 뭐예요?"}, local_model.LocalFirst(One("local"), One("api"), lambda: True), date(2026, 12, 31))
    assert len(by) == calls and (answer in out["answer"] if answer else web_answer.BAD_REPLY in out["answer"])
    assert all(r.get("by") == "local" for r in out["rejected"]) is saved


# Qwen4가 새 50문항에서 틀린 이유 중 코드 탓이던 것
def test_the_missing_word_of_the_question_is_searched_too():
    looked = []

    def search(q, **kw):
        looked.append(q)
        text = "예금잔액증명서 발급 당일에는 잔액 변동 불가" if "증명서" in q else "본문"
        return {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": q, "chunk_type": "약관_조", "source": {}, "text": text}]}
    pair = Pair()
    pair.first = local_model.LocalFirst(pair._one("api"), None, lambda: True)
    a = g.Agent(model=Pair()._one("api"), search_fn=search)
    a.ask("오늘 잔액증명서를 받았는데 예금자보호는 어떻게 돼요?", "s", DAY)
    assert looked[:2] == ["예금자보호", "잔액증명서"]
    found = [m.content for m in a.history("s") if isinstance(m, ToolMessage)] or [str(a.talk("s"))]
    assert "잔액 변동 불가" in found[0]


def test_rounded_amounts_are_allowed_only_when_they_are_really_rounded():
    known = ["이자 690,600원", "이자 1,006,930원"]
    ok = lambda s: answer_check.ungrounded_values(s, known, date(2026, 12, 30)) == []  # noqa: E731
    assert ok("이자가 약 31만 원 더 늘어나요.") and ok("약 31만 6천 원 더 받아요.") and ok("약 69만 원이에요.")
    assert not ok("약 40만 원 더 받아요.") and not ok("31만 원 더 받아요.") and not ok("약 50,000원이에요.")


def test_words_of_the_terms_are_not_small_talk():
    terms = "압류: 채무자의 특정한 재산에 대하여 처분을 금지하게 하는 법원의 조치. 가압류: 나중에 강제 집행을 할 목적으로 채무자의 재산을 임시로 확보하는 행위"
    said = "압류는 다음과 같아요. 채무자의 특정한 재산을 처분하지 못하게 금지하는 법원의 조치입니다. 나중에 강제 집행을 할 목적으로 재산을 임시로 확보하는 행위도 있습니다."
    junk = "압류와는 다른 이야기예요. 김치찌개는 돼지고기를 먼저 볶고 두부와 대파를 넣어 천천히 끓이면 됩니다. 마지막에 간을 맞추면 맛있어요."
    assert scope.reply_off_topic("압류가 뭐예요?", said) and not scope.reply_off_topic("압류가 뭐예요?", said, evidence=terms)
    assert scope.reply_off_topic("압류가 뭐예요?", junk, evidence=terms)


def test_my_other_money_stays_with_the_question_before():
    assert len(questions.split("지급정지가 걸리면 며칠 동안 묶이나요? 제 원래 돈도 못 찾아요?")) == 1
    assert len(questions.split("일부해지 몇 번 돼요? 남은 돈은 이자가 어떻게 돼요?")) == 2


def test_a_terms_question_answered_without_any_search_is_searched():
    state = {"messages": [HumanMessage("지급정지가 걸리면 며칠 동안 묶이나요?")]}
    assert g.forced_tool(AIMessage(content="제가 할 수 있는 범위가 아닙니다."), state) == "search"
    assert g.forced_tool(AIMessage(content="안녕하세요."), {"messages": [HumanMessage("안녕하세요")]}) is None


# 리뷰에서 나온 것 (Gemini, 2026-12-31)
def test_key_terms_are_not_found_inside_other_words():
    for s in ("중도해지 방법인가요?", "영업점 상담보다 빠르나요?", "양도소득세는요?", "일상속 예금", "문서명이 뭐예요?"):
        assert not g.KEY_TERMS.search(s), s
    assert g.KEY_TERMS.findall("법인도 돼요? 담보로 잡힌 예금 양도와 상속은요?") == ["법인", "담보", "양도", "상속"]


def test_a_word_written_with_a_space_is_not_searched_again():
    looked = []

    def search(q, **kw):
        looked.append(q)
        return {"status": "ok", "query": q, "results": [{"rank": 1, "chunk_id": "a", "chunk_type": "약관_조", "source": {}, "text": "일부해지는 2회까지"}]}
    g.Agent(model=Pair()._one("api"), search_fn=search).ask("예금 일부 해지 몇 번 돼요?", "s", DAY)
    assert looked == ["예금자보호"]


def test_amounts_and_words_that_only_look_like_an_estimate():
    today = date(2026, 12, 30)
    assert answer_check.ungrounded_values("해약 31만 원이에요.", ["이자 316,330원"], today) and answer_check.ungrounded_values("약 31만 원이에요.", ["이자 690,600원", "이자 1,006,930원"], today)
    junk = "김치찌개는 다음과 같은 방법으로 경우에 따라 쉽게 만들 수 있습니다."
    assert scope.off_share(junk, "다음 경우 같은 방법 있습니다 경우에 따라 만기 해지") == 1.0


def test_unrelated_first_sentence_keeps_its_own_place():
    assert len(questions.split("오늘 날씨 어때요? 기존 예금 바로 찾을 수 있나요?")) == 2


class Spent(Pair):
    """하루 한도가 다 찬 API."""
    def _one(self, who):
        real = super()._one(who)
        if who == "local":
            return real

        class One:
            def invoke(_, msgs):
                raise g.tc.BudgetExceeded("오늘 모델 사용 한도(200회)에 도달했어요.")
        return One()


def test_when_the_daily_limit_is_used_up(judge):
    judge[1][0] = g.tc.BudgetExceeded("한도")
    ok = run(Spent())
    assert ok["answer"] == LOCAL and ac._saved == []                               # 코드 점검은 통과한 답
    many = run(Spent(), "예금자보호는 이자도 되나요? 그리고 만기가 휴일이면 어떻게 돼요?", "t")
    assert many["error"] is None and many["answer"].count(LOCAL) == 2
    judge[1][0] = "틀림"
    bad = run(Spent())
    assert bad["answer"] == g.UNSAFE_TEXT and bad["error"] is None and ac._saved == []      # 틀렸다고 나온 답은 보여 주지도 저장하지도 않는다


def test_a_retry_after_the_api_answered_is_never_given_to_the_local_model(judge):
    pair = Pair(api="예금 이자는 7,777,000원이에요.")
    pair.first.rest_until = float("inf")
    a = g.Agent(model=pair, search_fn=tg.rule_search())
    seen = pair.first.api.invoke

    def wake(msgs):
        out = seen(msgs)
        pair.first.rest_until = 0.0 if not out.tool_calls else float("inf")      # 답을 쓴 직후 내 모델이 다시 켜졌다
        return out
    pair.first.api = type("A", (), {"invoke": staticmethod(wake)})()
    a.ask(Q, "s", DAY)
    assert "local" not in pair.by


# 새 50문항 1번째에서 틀린 것 중 코드 탓이던 것
def test_code_side_misses_of_the_new_questions(monkeypatch):
    from app import answer_check as check, bank_rates
    monkeypatch.setattr(bank_rates, "enabled", lambda: True)
    for s in ("직원 좀 연결해 주세요", "담당자분이랑 통화하고 싶어요", "직원 연결해 주세요"):
        assert check.handoff_request(s), s
    assert not check.handoff_request("직원이 바뀌면 어떻게 돼요?")
    plan = lambda s: bank_rates.plan(s, "", {}, date(2026, 12, 31))  # noqa: E731
    assert plan("은행이 예금 금리를 변경하면 홈페이지에 며칠 게시해요?") is None and plan("신한은행 예금 금리 알려줘")["banks"] == ["신한은행"]
    assert len(questions.split("수표로 입금할 때 배서는 누가 해요? 금액은 어디 적힌 걸 기준으로 처리해요?")) == 1


def test_the_check_is_told_what_the_code_calculated(judge):
    def result(name, body):
        return ToolMessage(json.dumps(body, ensure_ascii=False), tool_call_id=name, name=name)
    calls = AIMessage(content="", tool_calls=[{"name": n, "args": {}, "id": n} for n in ("search_terms", "calc_interest")])
    state = {"messages": [HumanMessage("이자는 얼마이고 언제 받아요?"), calls, result("search_terms", {"status": "ok", "results": [{"text": "본문 A"}]}), result("calc_interest", {"status": "ok", "interest_krw": 14810})]}
    assert g._judged(AIMessage(content="세전 이자는 14,810원이에요."), state) is None
    assert "본문 A" in judge[0][0][2] and "14810" in judge[0][0][2]
