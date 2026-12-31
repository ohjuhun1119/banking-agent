#!/usr/bin/env bash
# Mac에서 Qwen4 모델 서버를 켠다. 주소는 127.0.0.1에만 열고 접속 키를 건다 (이 Mac에서 시험할 때만 쓴다. 운영은 scripts/modal_model). 보통은 install.sh가 등록한 launchd가 부른다.
set -euo pipefail
BENCH="${QWEN4_HOME:-$HOME/LLM-Projects/qwen4-bench}"
KEY_FILE="$HOME/.config/banking-mac-model/key"
[ -s "$KEY_FILE" ] || { echo "접속 키가 없습니다. scripts/mac_model/install.sh를 먼저 실행하세요." >&2; exit 1; }
export POLYSTRATA_PKG_DIR="$BENCH/pkg"
STRATA_API_KEY="$(cat "$KEY_FILE")"          # 명령줄 인자로 넘기면 프로세스 목록에 보인다
export STRATA_API_KEY
# caffeinate -s: 전원이 연결된 동안 잠들지 않게 한다 (화면은 꺼져도 된다)
exec caffeinate -s bash "$BENCH/PolyStrata/terminal/tools/run-qwen4.sh" \
  --model "$BENCH/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  --mode single-lossless --context 8192 --host 127.0.0.1 --port "${QWEN4_PORT:-18081}"
