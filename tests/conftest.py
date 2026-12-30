"""모든 시험이 실제 상담 요청 DB(data/handoff.sqlite3)를 건드리지 않게 임시 경로를 쓴다."""
import pytest


@pytest.fixture(autouse=True)
def _temporary_handoff_db(tmp_path, monkeypatch):
    from app.tools import handoff
    monkeypatch.setattr(handoff, "DB_PATH", tmp_path / "handoff.sqlite3")
    from app import traces
    monkeypatch.setattr(traces, "DB_PATH", tmp_path / "traces.sqlite3")


@pytest.fixture(autouse=True)
def _temporary_llm_usage_db(tmp_path, monkeypatch):
    from app import usage
    monkeypatch.setattr(usage, "DB_PATH", tmp_path / "llm_usage.sqlite3")


@pytest.fixture(autouse=True)
def _no_web_search(monkeypatch):
    """키가 있는 컴퓨터에서도 진짜로 찾지 않고, 앞 시험이 받은 글을 다시 쓰지 않는다."""
    from app.tools import bank_pages, web_search
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(web_search, "_cache", {})
    monkeypatch.setattr(bank_pages, "_cache", {})
