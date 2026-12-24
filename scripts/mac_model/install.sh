#!/usr/bin/env bash
# Mac 로그인 때 Qwen4 모델 서버가 자동으로 켜지게 등록한다. 꺼지면 launchd가 다시 켠다.
#   bash scripts/mac_model/install.sh          등록하고 바로 켠다 (접속 키가 없으면 만든다)
#   bash scripts/mac_model/install.sh remove   끄고 등록을 지운다 (키와 모델 파일은 남긴다)
set -euo pipefail
LABEL=local.banking-mac-model
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
CONF="$HOME/.config/banking-mac-model"
RUN="$(cd "$(dirname "$0")" && pwd)/run.sh"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
if [ "${1:-}" = remove ]; then
  rm -f "$PLIST"
  echo "껐습니다. 다음 로그인부터 켜지지 않습니다."
  exit 0
fi
mkdir -p "$CONF" "$HOME/Library/LaunchAgents"
chmod 700 "$CONF"
[ -s "$CONF/key" ] || (umask 077 && openssl rand -hex 32 > "$CONF/key")
cat > "$PLIST" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$RUN</string></array>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>60</integer>
  <key>StandardOutPath</key><string>$CONF/server.log</string>
  <key>StandardErrorPath</key><string>$CONF/server.log</string>
</dict></plist>
P
plutil -lint -s "$PLIST"
until launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null; do sleep 2; done      # bootout이 끝나기 전이면 잠시 거절된다
echo "켰습니다. 모델을 올리는 데 몇 분 걸릴 수 있습니다. 로그: $CONF/server.log"
