"""운영자 CLI (서버에서 실행): 초대 코드 발급, 운영자 만들기, 계정 정지, 비밀번호 재설정, 목록.

  docker compose -f compose.yaml -f compose.prod.yaml exec api python -m app.users invite --days 7
  ... python -m app.users create-admin <아이디>     (비밀번호는 입력창에서 받는다, 화면에 남지 않는다)
  ... python -m app.users disable|set-password <아이디>   /   ... python -m app.users list
"""
from __future__ import annotations

import argparse
import getpass
import sys

from app import accounts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="app.users")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("invite").add_argument("--days", type=int, default=7)
    for name in ("create-admin", "disable", "set-password"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list")
    args = ap.parse_args(argv)
    if not accounts.enabled():
        print("ACCOUNTS_DB 환경변수가 필요합니다.", file=sys.stderr)
        return 1
    try:
        if args.cmd == "invite":
            print(f"초대 코드 ({args.days}일 안에, 한 번만 사용 가능): {accounts.create_invite(args.days)}")
        elif args.cmd == "create-admin":
            accounts.create_user(args.username, getpass.getpass("비밀번호: "), "admin")
            print(f"운영자 {args.username} 를 만들었습니다.")
        elif args.cmd == "set-password":
            accounts.set_password(args.username, getpass.getpass("새 비밀번호: "))
            print(f"{args.username} 의 비밀번호를 바꾸고 로그인 세션을 모두 끊었습니다.")
        elif args.cmd == "disable":
            accounts.disable(args.username)
            print(f"{args.username} 를 정지했습니다.")
        else:
            for u in accounts.list_users():
                print(f"{u['username']}\t{u['role']}\t{'정지' if u['disabled'] else '사용 중'}\t{u['created_at']}")
    except accounts.AccountError as e:
        print(str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
