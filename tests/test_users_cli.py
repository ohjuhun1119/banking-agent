"""운영자 CLI: 서버에서 초대 코드 발급, 운영자 생성, 정지, 비밀번호 재설정."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import accounts, users  # noqa: E402


@pytest.fixture(autouse=True)
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("ACCOUNTS_DB", str(tmp_path / "a.sqlite3"))


def test_invite_prints_a_code_that_works_for_signup(capsys):
    assert users.main(["invite", "--days", "3"]) == 0
    code = capsys.readouterr().out.strip().splitlines()[-1].split()[-1]
    assert accounts.signup("alice", "pass-word-1", code)


def test_create_admin_reads_the_password_without_echo_and_makes_an_admin(monkeypatch, capsys):
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": "admin-pass-1")
    assert users.main(["create-admin", "boss"]) == 0
    token = accounts.login("boss", "admin-pass-1", "ip")
    assert accounts.user_for_token(token)["role"] == "admin"
    assert "admin-pass-1" not in capsys.readouterr().out


def test_disable_list_and_set_password(monkeypatch, capsys):
    accounts.create_user("alice", "pass-word-1")
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": "new-pass-word")
    assert users.main(["set-password", "alice"]) == 0
    assert accounts.login("alice", "new-pass-word", "ip")
    assert users.main(["disable", "alice"]) == 0
    capsys.readouterr()
    users.main(["list"])
    out = capsys.readouterr().out
    assert "alice" in out and "정지" in out


def test_an_unknown_user_or_missing_accounts_db_is_a_clear_error(monkeypatch, capsys):
    assert users.main(["disable", "ghost"]) == 1
    monkeypatch.delenv("ACCOUNTS_DB")
    assert users.main(["list"]) == 1
    assert "ACCOUNTS_DB" in capsys.readouterr().err
