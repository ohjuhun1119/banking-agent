"""Modal에 띄운 Qwen4(scripts/modal_model)를 먼저 쓰고, 안 되면 API 모델로 넘긴다. LOCAL_MODEL_URL을 비우면 꺼진다 (지금처럼 API만 쓴다).

  LOCAL_MODEL_URL    OpenAI 호환 주소 (예: https://<이름>.modal.direct/v1). 시험할 때는 맥의 PolyStrata도 된다
  LOCAL_MODEL_KEY    그 서버의 접속 키 (Modal은 Proxy Token의 <ID>.<Secret>)

API로 넘기는 경우: 다른 질문을 처리하는 중, 연결 안 됨, 서버가 꺼져 있거나 켜지는 중(켜져 있는지 묻는 요청이 Modal 서버를 깨운다), 키가 틀림, 답하다가 끊김.
한 번 실패하면 REST 초 동안 건너뛴다. 답하다가 끊기면 쓰던 글을 버리고 API가 처음부터 다시 쓴다.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from app import llm_metrics

log = logging.getLogger(__name__)
NAME = "qwen4-35b-a3b"
# Qwen4가 개발용 46문항에서 점검에 걸린 답 21건의 버릇: 예시 날짜 지어 쓰기, 한자 섞기, 도구 결과에 없는 세율 · 기간 덧붙이기 (2026-12-24)
NOTE = """답은 한글로만 쓰고 한자나 다른 나라 글자를 섞지 않는다.
되물을 때 날짜나 금액의 예시를 들지 않는다. '예: 2026년 1월 1일'처럼 쓰지 말고 필요한 항목 이름만 적는다.
도구 결과에 없는 세율, 퍼센트, 기간, 날짜는 쓰지 않는다. 분수를 퍼센트로 바꾸지 않는다."""
_rests: dict[str, dict] = {}     # 서버 주소별로 언제까지 쉬는지
_api_only: ContextVar = ContextVar("api_only", default=False)
REST = 30.0                   # 초
SLOW, SLOW_REST = 60.0, 300.0 # 답은 했지만 이보다 오래 걸리면 서버가 힘든 상태로 보고 더 오래 쉰다
CHECK_TIMEOUT = 3.0           # 부르기 전에 켜져 있는지 묻는 시간. Modal은 서버가 꺼져 있어도 연결을 받아 주므로 연결 제한만으로는 알 수 없다
# shortcut: 조각 사이의 침묵만 재고 쓰고 있는 답은 끊지 않는다. 느린 답 하나는 끝까지 기다리고 다음 질문부터 API로 보낸다 (SLOW)
READ_TIMEOUT = 40.0           # 30분 시험에서 답 하나가 가장 길 때 32초였다


def url() -> str:
    return (os.environ.get("LOCAL_MODEL_URL") or "").strip().rstrip("/")


@contextmanager
def api_only(or_local: bool = False):
    """이 안에서는 API 모델만 부른다: 내 모델의 답이 점검에 걸려 다시 쓸 때. or_local: 하루 한도가 찼으면 내 모델이 답한다 (질문이 여러 개인 메시지)."""
    token = _api_only.set("prefer" if or_local else True)
    try:
        yield
    finally:
        _api_only.reset(token)


class LocalFirst:
    """invoke(messages): local을 먼저 부르고 안 되면 api를 부른다. is_up()은 모델이 답할 준비가 됐는지 알려 준다."""

    def __init__(self, local, api, is_up):
        self.local, self.api, self.is_up = local, api, is_up
        self.busy = threading.Lock()            # 모델 서버는 한 번에 하나만 처리한다. shortcut: 이 프로세스 안에서만 안다 (uvicorn 프로세스를 늘리면 따로 센다)
        self.rest = {"until": 0.0}              # build()는 같은 서버를 쓰는 모델끼리 나눠 갖게 한다: 말뜻을 읽다가 꺼진 것을 알았으면 답할 때 또 확인하지 않는다

    @property
    def rest_until(self) -> float:
        return self.rest["until"]

    @rest_until.setter
    def rest_until(self, at: float) -> None:
        self.rest["until"] = at

    def invoke(self, messages):
        only = _api_only.get()
        if only == "prefer":
            from app.tool_calling import BudgetExceeded
            try:
                return self.api.invoke(messages)
            except BudgetExceeded:
                only = False
        if not only and time.monotonic() >= self.rest_until and self.busy.acquire(blocking=False):
            try:
                if not self.is_up():
                    raise ConnectionError("모델이 준비되지 않았습니다")
                start = time.monotonic()
                ai = self.local.invoke(messages)
                if time.monotonic() - start > SLOW:
                    self.rest_until = time.monotonic() + SLOW_REST
                    log.warning("Qwen4가 느려서 %d초 동안 API를 씁니다", SLOW_REST)
                llm_metrics.mark_local()
                return ai
            except Exception as e:                # 어떤 이유든 사용자는 답을 받아야 한다
                self.rest_until = time.monotonic() + REST
                log.warning("Qwen4를 %d초 건너뛰고 API로 넘깁니다: %s", REST, type(e).__name__)
                llm_metrics.restart()
            finally:
                self.busy.release()
        return self.api.invoke(messages)


def build(specs, api, max_tokens: int, schema: dict | None = None):
    """LOCAL_MODEL_URL이 있으면 LocalFirst, 없으면 api 그대로."""
    if not url():
        return api
    import httpx
    from langchain_core.messages import SystemMessage
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI
    key = os.environ.get("LOCAL_MODEL_KEY") or "none"
    http = httpx.Client(trust_env=False)
    timeout = httpx.Timeout(READ_TIMEOUT if not schema else 8.0, connect=CHECK_TIMEOUT)
    chat = ChatOpenAI(base_url=url(), api_key=key, model=NAME, temperature=0, max_tokens=max_tokens, timeout=timeout, max_retries=0, reasoning_effort="none",
                      streaming=True, stream_usage=True, http_client=http, callbacks=[llm_metrics.TokenListener()])
    chat = chat.bind_tools(specs) if specs else chat.bind(response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}) if schema else chat      # vLLM이 정해 둔 모양의 JSON만 쓰게 한다

    def is_up() -> bool:
        res = http.get(url().removesuffix("/v1") + "/health", headers={"Authorization": f"Bearer {key}"}, timeout=CHECK_TIMEOUT)
        return res.status_code == 200 and (not res.content or res.json().get("loaded") is True)      # vLLM은 준비되면 빈 200을 준다. 꺼져 있으면 Modal이 503을 주면서 켜기 시작한다

    def with_note(messages):
        """맨 앞 시스템 메시지 끝에 NOTE를 붙인다 (받은 목록은 고치지 않는다: 실패하면 API가 원래 메시지를 쓴다)."""
        if messages and isinstance(messages[0], SystemMessage):
            return [SystemMessage(content=f"{messages[0].content}\n{NOTE}"), *messages[1:]]
        return messages

    first = LocalFirst(RunnableLambda(with_note) | chat if specs else chat, api, is_up)
    first.rest = _rests.setdefault(url(), first.rest)
    return RunnableLambda(first.invoke)
