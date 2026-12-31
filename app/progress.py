"""답을 만드는 동안 화면에 알리는 것 (/chat/stream): 지금 실제로 하는 작업(status), 모델이 쓰고 있는 답의 다음 글(delta), 여러 질문 중 끝난 답(part).
listener를 정한 요청에서만 알리고, 정하지 않으면(기존 /chat · 평가 · 명령줄) 아무 일도 하지 않는다."""
from __future__ import annotations

from contextvars import ContextVar

STEPS = {                                                     # 작업: (하는 중, 끝난 뒤)
    "read": ("질문을 살펴보는 중입니다", "질문을 살펴봤습니다"),
    "search_terms": ("약관을 찾는 중입니다", "약관을 찾아봤습니다"),
    "calc_interest": ("이자를 계산하는 중입니다", "이자 계산을 마쳤습니다"),
    "lookup_termination_rate": ("해지 금리를 확인하는 중입니다", "해지 금리를 확인했습니다"),
    "request_handoff": ("상담 요청을 저장하는 중입니다", "상담 요청 처리를 마쳤습니다"),
    "bank_rates": ("금융감독원에서 금리를 찾는 중입니다", "금리를 찾았습니다"),
    "web_search": ("웹에서 찾는 중입니다", "웹에서 찾아봤습니다"),
    "web_read": ("자료를 확인하는 중입니다", "자료를 확인했습니다"),
    "write": ("답변을 정리하는 중입니다", "답변을 확인했습니다"),
    "switch": ("다른 모델로 답변을 다시 쓰는 중입니다", "다른 모델로 다시 썼습니다"),
    "correct": ("자료와 다른 곳이 있어 다시 쓰는 중입니다", "답변을 다시 썼습니다"),
    "rewrite": ("답변을 고쳐 쓰는 중입니다", "답변을 고쳐 썼습니다"),
}
listener: ContextVar = ContextVar("progress_listener", default=None)      # fn(이벤트 이름, 데이터)


def report(step: str) -> None:
    """새 작업을 알린다. 화면은 이때 쓰고 있던 글을 지운다."""
    fn = listener.get()
    if fn is not None and step in STEPS:
        doing, done = STEPS[step]
        fn("status", {"text": doing, "done": done})


def check(text: str) -> None:
    """점검까지 끝난 답 전체를 보여 주고, 자료와 대조하고 있다고 알린다. 화면은 이 글을 지우지 않는다."""
    fn = listener.get()
    if fn is not None:
        fn("draft", {"text": text, "note": "자료와 대조하고 있어요"})


def finish_part(text: str) -> None:
    """여러 질문 중 하나의 답이 끝났다. 점검이 끝난 글이라 화면은 지우지 않고 남겨 둔다."""
    fn = listener.get()
    if fn is not None:
        fn("part", {"text": text})


def titled(fn, heading: str):
    """쓰는 중인 글의 맨 앞에 제목을 붙이는 listener. 새 작업(status)이 오면 화면이 글을 지우므로 제목도 다시 보낸다."""
    shown = False

    def send(name, data):
        nonlocal shown
        if name == "draft":
            data = {**data, "text": heading + data["text"]}
        if name == "delta" and not shown:
            data = {"text": heading + data["text"]}
        shown = name in ("delta", "draft")
        fn(name, data)
    return send


def write(text: str) -> None:
    fn = listener.get()
    if fn is not None:
        fn("delta", {"text": text})
