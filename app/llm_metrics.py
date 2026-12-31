"""모델 호출 성능 지표: 호출 한 번마다 걸린 시간 · 첫 글자 시간 · 토큰 수 · tps를 만든다.

  ms             호출 전체 시간
  ttft_ms        첫 글자 시간. 모델이 첫 토큰을 만들기까지 (모델을 메모리에 올린 시간 포함)
  input_tokens   모델이 읽은 토큰, output_tokens 모델이 쓴 토큰 (도구 호출도 포함)
  model          실제로 답한 모델 이름
  tps            생성 속도 = 쓴 토큰 / 쓰는 데 걸린 시간. 읽는 시간은 넣지 않는다
Ollama는 서버가 잰 시간을 쓴다. API 모델은 스트리밍일 때만 첫 글자 시간과 tps를 알 수 있고, 아니면 None이다.
"""
from __future__ import annotations

import time
from collections import Counter
from contextvars import ContextVar
from statistics import median

from langchain_core.callbacks import BaseCallbackHandler

_call: ContextVar = ContextVar("llm_call", default=None)          # 지금 부르는 호출: {"arrivals": [시각], "text": 지금까지의 글, "on_text": fn 또는 None}


class TokenListener(BaseCallbackHandler):
    """내용이 있는 조각이 도착한 시각을 남기고(맨 앞의 빈 조각은 세지 않는다), 지금까지 쓴 글을 on_text에 넘긴다."""

    def on_llm_new_token(self, token, *, chunk=None, **kwargs):
        call = _call.get()
        if call is None or not (token or getattr(getattr(chunk, "message", None), "tool_call_chunks", None)):
            return
        call["arrivals"].append(time.perf_counter())
        if isinstance(token, str) and token:
            call["text"] += token
            if call["on_text"] is not None:
                call["on_text"](call["text"])


def mark_local() -> None:
    """이 호출에 내가 띄운 모델(app/local_model.py)이 답했다고 적는다."""
    call = _call.get()
    if call is not None:
        call["local"] = True


def restart() -> None:
    """다른 모델로 처음부터 다시 부르기 전에, 실패한 호출이 남긴 조각과 글을 버린다. 쓰던 글이 없어졌다는 뜻으로 on_text에 빈 글을 넘긴다."""
    call = _call.get()
    if call is not None:
        call.update(arrivals=[], text="")
        if call["on_text"] is not None:
            call["on_text"]("")


def call_metrics(ai, start: float, end: float, arrivals=()) -> dict:
    used = getattr(ai, "usage_metadata", None) or {}
    meta = getattr(ai, "response_metadata", None) or {}
    tokens_out = used.get("output_tokens")
    ttft = tps = None
    if meta.get("eval_duration"):                             # Ollama: 나노초
        ttft = ((meta.get("load_duration") or 0) + (meta.get("prompt_eval_duration") or 0)) / 1e6
        tps = meta["eval_count"] / (meta["eval_duration"] / 1e9) if meta.get("eval_count") else None
    elif arrivals:
        ttft = (arrivals[0] - start) * 1000
        # shortcut: 서버가 글을 모아서 한 번에 보내면 속도를 알 수 없어 비워 둔다. 두 조각 이상일 때만 계산한다
        visible = (tokens_out or 0) - ((used.get("output_token_details") or {}).get("reasoning") or 0)      # 추론 토큰은 첫 글자 전에 만들어져 화면에 오지 않는다
        if visible > 1 and arrivals[-1] > arrivals[0]:
            tps = (visible - 1) / (arrivals[-1] - arrivals[0])
    return {"ms": round((end - start) * 1000), "ttft_ms": None if ttft is None else round(ttft), "input_tokens": used.get("input_tokens"),
            "output_tokens": tokens_out, "tps": None if tps is None else round(tps, 1),
            "model": meta.get("model_name") or meta.get("model")}


def measured_invoke(model, messages, on_text=None) -> tuple:
    """model.invoke(messages)를 부르고 (답, 지표)를 돌려준다. on_text(지금까지 쓴 글)는 글이 늘어날 때마다 불린다 (스트리밍 모델만)."""
    start = time.perf_counter()
    call = {"arrivals": [], "text": "", "on_text": on_text}
    token = _call.set(call)
    try:
        ai = model.invoke(messages)
    finally:
        _call.reset(token)
    return ai, {**call_metrics(ai, start, time.perf_counter(), call["arrivals"]), **({"local": True} if call.get("local") else {})}


def summarize(turns: list[list[dict]]) -> dict:
    """turns: 질문마다의 호출 지표 목록. 속도와 첫 글자 시간은 호출별 중앙값, 토큰 수는 모델을 부른 질문 하나의 합계 평균이다."""
    def mid(key, digits):
        values = [c[key] for t in turns for c in t if c.get(key) is not None]
        return round(median(values), digits) if values else None

    def per_question(key):
        sums = [sum(c[key] for c in t) for t in turns if t and all(c.get(key) is not None for c in t)]
        return round(sum(sums) / len(sums)) if sums else None

    ttft = mid("ttft_ms", 0)
    return {"calls": sum(len(t) for t in turns), "tps_p50": mid("tps", 1), "ttft_p50_ms": None if ttft is None else int(ttft),
            "input_tokens_avg": per_question("input_tokens"), "output_tokens_avg": per_question("output_tokens"),
            "models": dict(Counter(c["model"] for t in turns for c in t if c.get("model")))}
