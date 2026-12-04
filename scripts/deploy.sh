#!/usr/bin/env bash
# 서버에서 실행되는 배포 스크립트: 최신 main을 받아 다시 빌드하고, /health가 오르지 않으면 직전 커밋으로 되돌린다.
# CI가 `ssh 서버 'bash -s' < scripts/deploy.sh`로 흘려 넣어 실행한다 (서버에 이 파일을 미리 둘 필요 없음). 손으로 `bash scripts/deploy.sh`도 된다.
# 서버의 추적 파일을 직접 고치지 않았다는 전제다 (.env · data/ 는 추적 밖). 서버에만 있는 커밋이 있으면 합치지 않고 멈춘다.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/banking-agent}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/health}"
HEALTH_TRIES="${HEALTH_TRIES:-30}"          # 4초 간격 × 30번 = 최대 2분
HEALTH_WAIT="${HEALTH_WAIT:-4}"

build() {   # 트레이스 덮개(-f compose.tracing.yaml)를 빼면 서버 트레이스가 끊긴다
    docker compose -f compose.yaml -f compose.prod.yaml -f compose.tracing.yaml up -d --build < /dev/null
}

healthy() {
    local i
    for ((i = 0; i < HEALTH_TRIES; i++)); do
        curl -fsS "$HEALTH_URL" > /dev/null 2>&1 < /dev/null && return 0
        sleep "$HEALTH_WAIT"
    done
    return 1
}

main() {
    cd "$REPO_DIR"
    local prev
    prev="$(git rev-parse HEAD)"
    git fetch -q origin main
    git merge -q --ff-only origin/main
    echo "배포: ${prev:0:7} -> $(git rev-parse --short HEAD)"
    build
    if healthy; then
        echo "배포 완료 (헬스체크 통과)"
        return 0
    fi
    echo "헬스체크 실패: ${prev:0:7}로 되돌립니다" >&2
    git reset -q --hard "$prev"
    build
    return 1
}

main "$@"      # 표준입력으로 흘려 넣어도 함수 전체를 읽은 뒤에 실행된다
