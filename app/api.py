"""확인용 화면을 띄우는 FastAPI 앱.

실행: 레포 루트에서  uvicorn app.api:app --reload      (브라우저에서 http://127.0.0.1:8000)

지금은 청크 탐색, 검색 결과 확인, 질문 일괄 확인, 채팅, 이자 계산, 도구 호출(5일차), 에이전트(6일차) 화면을 제공한다.
6~8일차에 에이전트가 생기면 같은 앱에 /api/chat 을 추가해 채팅 화면으로 확장한다.
"""
import contextvars
import hmac
import json
import logging
import os
import queue
import re
import sys
import threading
from urllib.parse import parse_qs
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rag"))        # rag/ 스크립트가 'from search import ...' 방식이라 경로를 추가한다

import check_search  # noqa: E402
import vectorstore  # noqa: E402
import bm25 as bm25lib  # noqa: E402
import rerank as rerank_lib  # noqa: E402
from search import DEFAULT_MODE, DEFAULT_RERANK, search_terms  # noqa: E402

from app import chat  # noqa: E402
from app import tool_calling  # noqa: E402
from app import graph as agent_graph  # noqa: E402
from app import accounts  # noqa: E402
from app import history  # noqa: E402
from app import local_model  # noqa: E402
from app import progress  # noqa: E402
from app import suggest  # noqa: E402
from app import usage  # noqa: E402
from app import traces  # noqa: E402
from app.login_page import SECURITY_HEADERS, render as render_login, render_account  # noqa: E402
from app.tools import interest as interest_tool  # noqa: E402
from app.tools import interest_cases  # noqa: E402

sys.path.insert(0, str(ROOT / "eval"))      # 도구 호출 탭이 확인용 질문(tool_cases)과 채점(tool_check)을 함께 쓴다
import tool_cases  # noqa: E402
import tool_check  # noqa: E402

CHUNKS = ROOT / "rag" / "chunks" / "chunks.jsonl"
STATIC = Path(__file__).resolve().parent / "static"

def _warm_up() -> None:
    """형태소 분석기(Kiwi)는 처음 부를 때 몇 초 걸린다. 서버가 뜨는 동안 백그라운드에서 미리 불러 둔다."""
    try:
        bm25lib.tokenize("워밍업")
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="금융 상담 Agent 확인 화면", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _key_ok(given: str, key: str) -> bool:
    return hmac.compare_digest(given.encode(), key.encode())


COOKIE_AGE = 60 * 60 * 24 * 7
_USER_ROUTES = [("GET", re.compile(p)) if m == "GET" else (m, re.compile(p)) for m, p in [
    ("GET", r"/"), ("POST", r"/chat"), ("POST", r"/chat/stream"), ("DELETE", r"/chat/[^/]+"), ("POST", r"/chat/[^/]+/suggestions"), ("POST", r"/api/calc"), ("GET", r"/api/chunks/[^/]+"),
    ("GET", r"/api/me"), ("GET", r"/api/history"), ("DELETE", r"/api/history"), ("POST", r"/logout"), ("GET", r"/static/.*")]]
_OPEN_PATHS = ("/health", "/login", "/signup")


def _user_may(method: str, path: str) -> bool:
    return any(m == method and rx.fullmatch(path) for m, rx in _USER_ROUTES)        # 허용 목록 밖은 admin만


def _client_ip(request) -> str:
    return request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "")


def _set_session(res, request, token: str):
    res.set_cookie("sid", token, httponly=True, samesite="strict", max_age=COOKIE_AGE, secure=request.headers.get("x-forwarded-proto") == "https")
    return res


async def _account_gate(request, call_next):
    """계정 모드: 로그인한 사용자(세션 쿠키)만, 역할별 경로만 통과한다. X-API-Key 헤더는 운영자 점검용으로 남긴다."""
    path = request.url.path
    if path not in _OPEN_PATHS:
        user = accounts.user_for_token(request.cookies.get("sid", ""))
        key = os.environ.get("API_KEY")
        if user is None and key and _key_ok(request.headers.get("x-api-key", ""), key):
            user = {"id": None, "username": "api-key", "role": "admin"}
        if user is None:
            if path in ("/", "/debug"):
                return RedirectResponse("/login", status_code=303)
            return JSONResponse({"detail": "로그인이 필요합니다"}, status_code=401)
        if user["role"] != "admin" and not _user_may(request.method, path):
            return JSONResponse({"detail": "권한이 없습니다"}, status_code=403)
        request.state.user = user
    return await call_next(request)


@app.middleware("http")
async def require_api_key(request, call_next):
    """계정 모드(ACCOUNTS_DB)면 _account_gate. 아니면 API_KEY 환경변수가 있을 때 /health · /login 말고는 X-API-Key 헤더 또는 로그인으로 받은 쿠키가 같아야 통과한다 (공개 배포용). 둘 다 없으면 열려 있다 (로컬 개발).
    브라우저는 헤더를 못 보내서 /login이 키를 쿠키로 바꿔 준다. 주소창 키(?api_key=)는 기록에 남아 받지 않는다.
    shortcut: 접근 키 모드에서는 키 하나를 모두가 나눠 쓴다 (쿠키 값도 그 키). 사용자별 구분이 필요하면 계정 모드를 쓴다."""
    if accounts.enabled():
        return await _account_gate(request, call_next)
    key = os.environ.get("API_KEY")
    if key and request.url.path not in ("/health", "/login"):
        given = request.headers.get("x-api-key") or request.cookies.get("api_key", "")
        if not _key_ok(given, key):
            if request.url.path in ("/", "/debug"):
                return RedirectResponse("/login", status_code=303)                # 브라우저로 처음 연 사람은 로그인 화면으로
            return JSONResponse({"detail": "접근 키가 필요합니다"}, status_code=401)
    return await call_next(request)


async def _form(request) -> dict:
    return {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8", "replace")).items()}


def _account_page(kind: str, error: str = "", status: int = 200):
    return HTMLResponse(render_account(kind, error), status_code=status, headers=SECURITY_HEADERS)


@app.get("/login")
def login_page():
    if accounts.enabled():
        return _account_page("login")
    if not os.environ.get("API_KEY"):
        return RedirectResponse("/", status_code=303)
    return HTMLResponse(render_login(), headers=SECURITY_HEADERS)


@app.post("/login")
async def login(request: Request):
    if accounts.enabled():
        f = await _form(request)
        try:
            token = accounts.login(f.get("username", ""), f.get("password", ""), _client_ip(request))
        except accounts.LockedError as e:
            return _account_page("login", str(e), 429)
        except accounts.AccountError as e:
            return _account_page("login", str(e), 401)
        return _set_session(RedirectResponse("/", status_code=303), request, token)
    key = os.environ.get("API_KEY")
    if not key:
        return RedirectResponse("/", status_code=303)
    given = parse_qs((await request.body()).decode("utf-8", "replace")).get("key", [""])[0]
    if not _key_ok(given, key):
        return HTMLResponse(render_login(error=True), status_code=401, headers=SECURITY_HEADERS)
    res = RedirectResponse("/", status_code=303)
    res.set_cookie("api_key", key, httponly=True, samesite="strict", max_age=COOKIE_AGE,
                   secure=request.headers.get("x-forwarded-proto") == "https")        # Caddy가 HTTPS를 끝내고 넘기면 Secure (로컬 http 개발에서는 붙이지 않는다)
    return res


@app.get("/signup")
def signup_page():
    return _account_page("signup") if accounts.enabled() else RedirectResponse("/login", status_code=303)


@app.post("/signup")
async def signup(request: Request):
    if not accounts.enabled():
        return RedirectResponse("/login", status_code=303)
    f = await _form(request)
    try:
        accounts.signup(f.get("username", ""), f.get("password", ""), f.get("code", ""))
        token = accounts.login(f["username"], f["password"], _client_ip(request))
    except accounts.AccountError as e:
        return _account_page("signup", str(e), 400)
    return _set_session(RedirectResponse("/", status_code=303), request, token)


@app.post("/logout")
def logout(request: Request):
    accounts.logout(request.cookies.get("sid", ""))
    res = RedirectResponse("/login", status_code=303)
    res.delete_cookie("sid")
    return res


def _user_id(request) -> int | None:
    return (getattr(request.state, "user", None) or {}).get("id")


def _scoped(uid: int | None, session_id: str) -> str:
    """같은 session_id를 다른 사용자가 써도 대화와 확인된 값이 섞이지 않게 계정 모드에서는 사용자별 접두어를 붙인다."""
    return f"u{uid}-{session_id}" if uid is not None else session_id


@app.get("/api/history")
def my_history(request: Request):
    return {"items": history.recent_for(_user_id(request), 50)}


@app.delete("/api/history")
def clear_my_history(request: Request):
    return {"deleted": history.delete_for(_user_id(request))}


@app.get("/api/me")
def me(request: Request):
    u = getattr(request.state, "user", None) or {}
    return {"username": u.get("username"), "role": u.get("role")}


def load_chunks() -> list[dict]:
    if not CHUNKS.exists():
        return []
    return [json.loads(line) for line in CHUNKS.open(encoding="utf-8")]


def _label(meta: dict) -> str:
    return meta.get("article") or meta.get("section") or ""


@app.get("/")
def index():
    return FileResponse(STATIC / "service.html")                 # 사용자용 화면 (상담 · 이자 계산)


@app.get("/debug")
def debug_screen():
    return FileResponse(STATIC / "index.html")                   # 기존 개발용 확인 화면 (도구 호출 · 트레이스 · 검색 비교). 접근 키로 막힌다


@app.get("/api/status")
def status():
    index_count, hints = None, None
    if vectorstore.CHROMA_DIR.exists():
        try:
            col = vectorstore.get_collection()
            index_count = col.count()
            hints = sum(1 for m in col.get(include=["metadatas"])["metadatas"] if m.get("hint"))   # 인덱스에 실제로 들어간 것
        except Exception:
            index_count = None
    return {"chunks": len(load_chunks()), "index": index_count, "hints": hints,
            "bm25": bm25lib.load_index(vectorstore.bm25_path()) is not None, "rerank_available": rerank_lib.available(),
            "rerank_model": rerank_lib.RERANK_MODEL, "defaults": {"mode": DEFAULT_MODE, "rerank": DEFAULT_RERANK},
            "chat_model": chat.CHAT_MODEL if chat.CHAT_BACKEND != "fake" else "fake(테스트)",
            "embed_backend": vectorstore.EMBED_BACKEND, "embed_model": vectorstore.EMBED_MODEL}


@app.get("/api/meta")
def meta():
    rows = load_chunks()
    docs: dict[str, str] = {}
    for r in rows:
        docs[r["metadata"].get("doc_id", "")] = r["metadata"].get("doc_title", "")
    return {
        "docs": [{"id": k, "title": v} for k, v in docs.items()],
        "chunk_types": sorted({r["metadata"]["chunk_type"] for r in rows if r["metadata"].get("chunk_type")}),
        "products": sorted({r["metadata"]["product"] for r in rows if r["metadata"].get("product")}),
    }


@app.get("/api/chunks")
def list_chunks(q: str = "", doc: str = "", type: str = "", limit: int = Query(300, ge=1, le=1000)):
    items = []
    for r in load_chunks():
        m = r["metadata"]
        if doc and m.get("doc_id") != doc:
            continue
        if type and m.get("chunk_type") != type:
            continue
        label = _label(m)
        if q and q not in r["text"] and q not in label and q not in r["chunk_id"]:
            continue
        items.append({"chunk_id": r["chunk_id"], "doc_id": m.get("doc_id"), "doc_title": m.get("doc_title"),
                      "chunk_type": m.get("chunk_type"), "label": label, "length": len(r["text"])})
    return {"total": len(items), "items": items[:limit]}


@app.get("/api/chunks/{chunk_id}")
def get_chunk(chunk_id: str):
    for r in load_chunks():
        if r["chunk_id"] == chunk_id:
            return r
    raise HTTPException(status_code=404, detail=f"청크를 찾을 수 없습니다: {chunk_id}")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    product: str | None = None
    chunk_types: list[str] | None = None
    k: int = Field(5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid"] | None = None
    rerank: Literal["none", "cross", "llm"] | None = None
    max_distance: float | None = None


@app.post("/api/search")
def api_search(req: SearchRequest):
    kwargs = {"product": req.product or None, "chunk_types": req.chunk_types or None, "k": req.k,
              "mode": req.mode, "rerank": req.rerank}
    if req.max_distance is not None:               # 안 주면 search.py의 기본 거리 한도를 쓴다
        kwargs["max_distance"] = req.max_distance
    try:
        return search_terms(req.query, **kwargs)
    except (SystemExit, rerank_lib.RerankError) as e:   # Ollama 문제(SystemExit)나 리랭커 사용 불가는 서비스 불가로 알린다
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"검색 중 오류: {e}")


@app.get("/api/examples")
def examples():
    return [{"group": g, "question": q} for g, q, _, _ in check_search.QUESTIONS]


@app.get("/api/check")
def api_check(k: int = Query(5, ge=1, le=20), mode: Literal["dense", "bm25", "hybrid"] | None = None,
              rerank: Literal["none", "cross", "llm"] | None = None):
    try:
        rows = check_search.run_checks(k, mode, rerank)
    except rerank_lib.RerankError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except SystemExit as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"k": k, "mode": mode or DEFAULT_MODE, "rerank": rerank or DEFAULT_RERANK, "rows": rows, "summary": check_search.summarize(rows, k)}


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    product: str | None = None
    k: int = Field(5, ge=1, le=10)
    mode: Literal["dense", "bm25", "hybrid"] | None = None
    rerank: Literal["none", "cross", "llm"] | None = None


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """검색 -> 근거 전송 -> 답변을 토큰 단위로 스트리밍(SSE). 동기 제너레이터라 스레드풀에서 돌아 서버가 막히지 않는다."""
    events = chat.answer_events(req.question, req.product or None, req.k, req.mode, req.rerank)
    return StreamingResponse(chat.sse(events), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class CalcRequest(BaseModel):
    principal: int | float | str | None = None
    start_date: str | None = None
    maturity_date: str | None = None
    termination_date: str | None = None
    base_rate: float | str | None = None


@app.post("/api/calc")
def api_calc(req: CalcRequest):
    """중도해지 이자 계산 도구를 그대로 호출한다. 검증 실패도 오류가 아니라 status로 돌려준다 (에이전트가 읽는 형식과 같다)."""
    return interest_tool.calc_interest(**req.model_dump())


@app.get("/api/calc/cases")
def api_calc_cases():
    return interest_cases.CASES


# ---------- 5일차: 도구 호출 (Tool Calling) ----------
@app.get("/api/tools/spec")
def api_tool_spec(variant: Literal["short", "detailed", "examples"] = tool_calling.DEFAULT_VARIANT):
    """모델이 실제로 보는 도구 정의와 시스템 프롬프트."""
    return {"variant": variant, "model": tool_calling.TOOL_MODEL, "tools": tool_calling.tool_specs(variant),
            "system_prompt": tool_calling.SYSTEM_PROMPT, "today": tool_cases.TODAY}


@app.get("/api/tools/cases")
def api_tool_cases():
    return {"today": tool_cases.TODAY, "cases": [{"id": c["id"], "group": c["group"], "question": c["question"],
                                                  "expect": c["expect"]} for c in tool_cases.CASES]}


class ToolAskRequest(BaseModel):
    question: str = Field(min_length=1)
    variant: Literal["short", "detailed", "examples"] = tool_calling.DEFAULT_VARIANT
    execute: bool = False                      # True면 모델이 고른 도구까지 실행한다
    case_id: str | None = None                 # 확인용 질문이면 채점 결과도 함께 돌려준다
    today: str | None = None                   # 비우면 확인용 질문의 기준일(tool_cases.TODAY)


@app.post("/api/tools/ask")
def api_tool_ask(req: ToolAskRequest):
    """모델을 한 번 호출해 어떤 도구를 어떤 값으로 부르는지 보여준다. 결과를 모델에 다시 넘기는 반복은 6일차."""
    case = next((c for c in tool_cases.CASES if c["id"] == req.case_id), None) if req.case_id else None
    if req.case_id and case is None:
        raise HTTPException(status_code=404, detail=f"없는 질문 id: {req.case_id}")
    try:
        out = tool_calling.ask(req.question, req.variant, req.today or tool_cases.TODAY)
    except tool_calling.ToolCallingError as e:
        raise HTTPException(status_code=503, detail=str(e))
    if req.execute:
        out["tool_results"] = [{"name": c["name"], "args": c["args"], "result": tool_calling.run_tool(c["name"], c["args"])}
                               for c in out["tool_calls"]]
    if case and case["question"] == req.question:          # 질문을 고쳤으면 기대값이 맞지 않으므로 채점하지 않는다
        out["grade"] = tool_check.grade(case, out)
    return out


# ---------- 6일차: 에이전트 (agent ⇄ tools 반복, 세션별 대화) ----------
_agent = None


def get_agent() -> "agent_graph.Agent":
    """대화 저장소(MemorySaver)를 서버 하나가 공유한다. 서버를 다시 시작하면 대화는 사라진다."""
    global _agent
    if _agent is None:
        _agent = agent_graph.Agent()
    return _agent


class AgentAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field("web", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    today: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class AgentResetRequest(BaseModel):
    session_id: str = Field("web", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


@app.post("/api/agent/ask")
def api_agent_ask(req: AgentAskRequest):
    """한 질문을 에이전트에게 보낸다. 모델 호출이 실패해도 200으로 돌려주고 error 필드에 이유를 담는다 (그 질문은 대화에 남지 않는다)."""
    try:
        res = get_agent().ask(req.question.strip(), req.session_id, req.today)
    except ValueError as e:                                  # 존재하지 않는 날짜 (예: 2026-13-45)
        raise HTTPException(status_code=422, detail=f"today가 올바른 날짜가 아닙니다: {e}")
    res["trace_id"] = traces.record(res, req.question.strip())       # 도구 선택 과정을 남긴다 (실패해도 응답은 그대로)
    return res


@app.post("/api/agent/reset")
def api_agent_reset(req: AgentResetRequest):
    get_agent().reset(req.session_id)
    return {"session_id": req.session_id, "reset": True}


# ---------- 9일차: 공개 엔드포인트 /chat (세션 ID, 답변, 사용한 도구 목록, 근거, 응답 시간) ----------
class PublicChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field("default", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    today: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="시험용으로 오늘 날짜를 고정할 때만 쓴다 (YYYY-MM-DD)")


def chat_payload(res: dict, trace_id: int | None) -> dict:
    """/chat 응답: 화면용 상세(trace의 인자 원본 등)는 빼고 호출한 도구 목록과 근거만 돌려준다. 인자 원본은 트레이스 저장소(trace_id)에서 본다."""
    tools = [{"name": t["name"], "status": t["status"], "forced": t.get("forced_kind") if t.get("forced") else None, "retried": bool(t.get("retried")),
              "dropped": sorted(t.get("dropped") or {}), "filled": sorted(t.get("filled") or {}), "ms": t.get("ms")} for t in res.get("trace") or []]
    return {"session_id": res["session_id"], "answer": res["answer"], "saved_answer": res.get("saved_answer"), "error": res["error"], "stop_reason": res["stop_reason"], "tools": tools,
            "evidence": res.get("evidence") or [], "evidence_text": res.get("evidence_text") or "", "tool_calls": res["tool_calls"], "model_calls": res["model_calls"],
            "ms": res["ms"], "trace_id": trace_id}


@app.post("/chat")
def chat_endpoint(req: PublicChatRequest, request: Request):
    """한 질문에 답한다. 같은 session_id로 보내면 앞 대화와 확인된 값을 이어 받는다. 모델을 쓸 수 없으면 503(error에 이유)."""
    body, status = _answer(req, _question(req), _user_id(request))
    return JSONResponse(body, status_code=status)


def _question(req: PublicChatRequest) -> str:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="question이 비어 있습니다")
    try:
        if req.today:
            date.fromisoformat(req.today)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"today가 올바른 날짜가 아닙니다: {e}")
    return question


def _answer(req: PublicChatRequest, question: str, uid) -> tuple[dict, int]:
    """한 질문에 답하고 트레이스와 이력을 남긴다. 반환: (응답 내용, HTTP 상태 번호)"""
    token = usage.current_user.set(uid)                      # 이 요청의 모델 호출을 이 사용자 몫으로 센다
    try:
        res = get_agent().ask(question, _scoped(uid, req.session_id), req.today)
    finally:
        usage.current_user.reset(token)
    body = chat_payload(res, traces.record(res, question))
    body["session_id"] = req.session_id                      # 화면에는 보낸 그대로 돌려준다 (서버 안의 사용자별 접두어는 숨긴다)
    try:
        history.record(req.session_id, question, res.get("saved_answer") or res.get("answer") or "", res.get("stop_reason"), res.get("ms"), user_id=uid)
    except Exception:                                        # 기록이 안 돼도 답은 돌려준다
        pass
    return body, 503 if res["error"] else 200


@app.post("/chat/stream")
def chat_progress(req: PublicChatRequest, request: Request):
    """/chat과 같은 답을 SSE로 보낸다. 작업이 바뀔 때마다 status {text, done}, 모델이 쓰는 답은 delta {text}, 여러 질문 중 끝난 답은 part {text}, 마지막에 result {status, body}.
    delta는 쓰는 중인 글이라 버려질 수 있다: status가 오면 지우고, result의 답(점검이 끝난 답)으로 바꿔야 한다."""
    question, uid = _question(req), _user_id(request)
    events: queue.SimpleQueue = queue.SimpleQueue()

    def work():
        progress.listener.set(lambda name, data: events.put((name, data)))
        try:
            body, status = _answer(req, question, uid)
        except Exception:                                    # 이미 200으로 보내기 시작했으므로 실패도 result로 알린다
            logging.getLogger(__name__).exception("/chat/stream 처리 실패")
            body, status = {"error": "답변을 만들지 못했습니다"}, 500
        events.put(("result", {"status": status, "body": body}))

    def stream():
        while True:
            event = events.get()
            yield event
            if event[0] == "result":
                return
    threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()      # 화면이 끊겨도 답과 이력은 끝까지 남긴다 (/chat과 같다)
    return StreamingResponse(chat.sse(stream()), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/chat/{session_id}")
def chat_reset(session_id: str, request: Request):
    """그 세션의 대화와 확인된 값을 지운다."""
    get_agent().reset(_own_session(request, session_id))
    return {"session_id": session_id, "reset": True}


def _own_session(request: Request, session_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
        raise HTTPException(status_code=422, detail="session_id는 영문 · 숫자 · - · _ 64자까지입니다")
    return _scoped(_user_id(request), session_id)


@app.post("/chat/{session_id}/suggestions")
def chat_suggestions(session_id: str, request: Request):
    """방금 답에 이어 물을 질문 최대 3개 (app/suggest.py). 대화는 이 사용자의 세션에서만 읽고 바꾸지 않는다."""
    messages, memory = get_agent().talk(_own_session(request, session_id))
    return {"items": suggest.suggest(messages, memory)}


@app.get("/health")
def health():
    body = {"status": "ok", "provider": tool_calling.llm_provider(), "model": tool_calling.active_model_name(), "trace_log": traces.enabled()}
    if tool_calling.llm_provider() == "openai":                  # 돈이 나가는 모드에서만 오늘 사용량을 보여 준다
        from app import usage
        try:
            body.update(llm_calls_today=usage.used(), llm_daily_limit=usage.daily_limit())
        except ValueError as e:
            body["llm_limit_error"] = str(e)
        body["local_model"] = bool(local_model.url())            # 내 컴퓨터의 모델을 먼저 쓰도록 설정했는가 (지금 켜져 있는지는 아니다)
    return body
