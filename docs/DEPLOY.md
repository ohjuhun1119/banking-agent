# 서버 배포 순서 (Ubuntu 24.04 · Docker · Caddy)

서버 하나에 API · Ollama · Caddy(HTTPS · 요청 속도 제한)를 올리는 순서입니다. Oracle ARM(4 OCPU · 24GB) 기준이고 다른 서버도 같습니다.
이 순서는 Oracle ARM 서버(2 OCPU/12GB)에서 실제로 따라 해 보았고, 결과와 아직 못 본 것은 맨 아래에 적었습니다.

## 0. 준비물
- 서버의 공개 IP, SSH 개인 키 (아래 예는 `~/.ssh/oracle_banking`, 기본 사용자 `ubuntu`)
- 내 맥의 `rag/chunks/chunks.jsonl` (약관 청크, 깃에 없는 파일)
- (선택) HTTPS용 도메인. 없으면 HTTP로 먼저 확인하고 나중에 붙인다 (가입 없이 `sslip.io` 주소를 쓰는 방법은 7절).
- 서버의 보안 목록(Oracle 콘솔)에서 80 · 443이 열려 있어야 한다. 8000은 열지 않는다.

## 1. 접속해서 도구 설치
```bash
ssh -i ~/.ssh/oracle_banking ubuntu@<공개 IP>
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/ohjuhun1119/banking-agent.git && cd banking-agent
bash scripts/bootstrap.sh
exit
```
`scripts/bootstrap.sh`는 Docker와 compose 플러그인을 깔고, 서버 안의 방화벽(iptables)에서 80 · 443을 열고, 메모리가 24GB보다 작으면 스왑 4GB를 만든다. 끝나면 `docker` 그룹이 적용되도록 다시 접속한다.

## 2. 약관 청크 올리기 (내 맥에서)
```bash
ssh -i ~/.ssh/oracle_banking ubuntu@<공개 IP> 'mkdir -p ~/banking-agent/rag/chunks'
scp -i ~/.ssh/oracle_banking rag/chunks/chunks.jsonl ubuntu@<공개 IP>:~/banking-agent/rag/chunks/
```

## 3. 접근 키와 주소 정하기 (서버에서)
```bash
cd ~/banking-agent
cp .env.example .env
sed -i "s/^API_KEY=.*/API_KEY=$(openssl rand -hex 16)/" .env
grep API_KEY .env        # 이 값이 접근 키다. 안전한 곳에 적어 둔다.
```
도메인이 있으면 `.env`의 `SITE_ADDRESS=`에 적는다 (예: `mybank.duckdns.org`). 비워 두면 `:80`(HTTP)이다.

## 3-1. 데이터 폴더 준비 (서버에서, 처음 기동 전에 꼭)
```bash
cd ~/banking-agent
mkdir -p rag/chroma_db data
sudo chown -R 1000:1000 rag/chroma_db data
```
컨테이너 안의 앱은 uid 1000으로 돌아서 색인(`rag/chroma_db`)과 상담 요청 DB(`data/`)에 쓸 수 있어야 한다. 폴더가 없으면 Docker가 root 소유로 만들어 `unable to open database file`로 색인 만들기가 실패한다. Oracle Ubuntu의 `ubuntu` 사용자는 uid가 1001이라 `mkdir`만으로는 부족해서 `chown`까지 한다 (실제 서버에서 겪은 문제).

## 4. 기동
```bash
docker compose -f compose.yaml -f compose.prod.yaml up -d --build
docker compose -f compose.yaml -f compose.prod.yaml logs -f ollama-pull   # 모델(약 6GB) 내려받기 진행. 끝나면 Ctrl+C
```
처음에는 모델을 내려받느라 오래 걸린다. API는 모델 내려받기가 끝나야 시작하고, Caddy는 API가 정상이어야 시작한다.

## 5. 색인 만들기
```bash
docker compose -f compose.yaml -f compose.prod.yaml --profile build run --rm ingest
docker compose -f compose.yaml -f compose.prod.yaml restart api
```
`rag/chunks/chunks.jsonl`을 읽어 색인(62개)을 만든다. 맥의 컨테이너에서는 5초가 걸렸다.

## 6. 확인
```bash
curl -s http://localhost/health                                  # {"status":"ok",...}
curl -s -o /dev/null -w "%{http_code}\n" http://localhost/api/status   # 키 없이 401
KEY=$(grep ^API_KEY .env | cut -d= -f2)
curl -s -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question":"정기예금 중도해지하면 이자는 어떻게 돼요?","session_id":"t1"}' http://localhost/chat
```
내 맥에서도 `http://<공개 IP>/health`가 열리는지 본다 (안 열리면 보안 목록이나 서버 방화벽 문제). `/chat`은 CPU라 오래 걸린다 (4 OCPU/24GB에서 4~5분, 아래 '서버에서 실제로 확인한 것').
브라우저는 `http://<공개 IP>` (도메인이면 `https://<도메인>`)를 열고 접근 키를 입력한다.

## 7. 도메인과 HTTPS (선택)
`.env`의 `SITE_ADDRESS`를 도메인으로 바꾸고 `docker compose -f compose.yaml -f compose.prod.yaml up -d caddy`를 다시 실행하면 Caddy가 인증서를 자동으로 받고 갱신한다 (80 · 443이 열려 있어야 한다). `http`로 들어오면 `https`로 자동 이동한다(308).
- **가입 없이 쓰는 방법**: IP를 이름에 넣은 `sslip.io` 주소. 서버 IP가 `168.110.40.247`이면 `SITE_ADDRESS=168-110-40-247.sslip.io`. 이 이름은 그 IP로 연결되고(`python3 -c "import socket; print(socket.gethostbyname('168-110-40-247.sslip.io'))"`로 확인) 서버 쪽 설정은 위 한 줄이 전부다.
- **고정된 내 이름을 쓰려면**: DuckDNS 같은 무료 서비스에 가입해 서브도메인을 만들고 서버 IP를 연결한다 (가입은 직접 해야 하고, 인증서는 서버의 Caddy가 받으므로 DuckDNS 토큰은 필요 없다). 이름 여러 개를 함께 열려면 따옴표로 묶어 쉼표로 잇는다: `SITE_ADDRESS="banking-agent.duckdns.org, 168-110-40-247.sslip.io"` (이름마다 인증서를 따로 받는다).
- **DuckDNS로 확인함** (2026-11-27): `banking-agent.duckdns.org`가 서버 IP로 연결됨을 확인한 뒤 위 두 이름을 함께 넣자 두 이름 모두 Let's Encrypt 인증서가 발급되어 `https`가 정상이다. 서버 IP가 바뀌면 DuckDNS 화면에서 IP를 다시 입력해야 한다.
- **실제로 확인한 것** (2026-11-27, Oracle 서버): `SITE_ADDRESS=168-110-40-247.sslip.io`로 Let's Encrypt 인증서가 한 번에 발급됐다(`certificate obtained successfully`, 유효기간 2027-02-25까지, Caddy가 만료 전에 갱신). `https://.../health` 200, 인증서 검증 정상, `http`는 `https`로 이동. 로그인 쿠키는 HTTPS에서 `Secure`가 붙는다.
- **한계**: `sslip.io`는 외부 무료 서비스라 그 서비스의 DNS에 의존한다. 같은 이름 아래 인증서를 받는 사용자가 많아 발급 한도에 걸릴 수 있다 (Caddy가 다른 발급처로 넘어가 재시도한다). 오래 쓸 서비스라면 내 도메인을 권한다. HSTS(브라우저가 항상 https로만 접속하게 기억시키는 헤더)는 인증서 문제가 생기면 접속이 막힐 수 있어 일부러 넣지 않았다.

## 7-1. 접근 로그와 스캐너 확인
Caddy가 요청마다 접근 로그를 남긴다 (`caddy/Caddyfile`의 `log`). **접근 키(`X-API-Key`) · 쿠키 · `Authorization` · 주소창 키(`?api_key=`)는 로그에서 지운다**: Caddy가 기본으로 가리는 것은 Cookie와 Authorization뿐이라 `X-API-Key`는 따로 지우지 않으면 그대로 남는다. 가짜 비밀 값 5개로 보내 모두 지워지고 경로 · User-Agent는 남는 것을 서버에서 확인했다. 로그는 컨테이너 로그에만 쌓이고 10MB × 3개로 돌려 쓴다(`compose.prod.yaml`). 방문자 IP가 들어 있으니 밖으로 내보내지 않는다.
```bash
docker compose -f compose.yaml -f compose.prod.yaml logs caddy | python3 scripts/access_report.py --me <내 IP>
```
- **확인한 결과** (2026-11-27, 로그를 켠 뒤 약 5분): 외부 요청은 7개 IP에서 19건이었고 경로는 `/` · `/login` · `/favicon.ico` · `/robots.txt`뿐이었다 (`/chat` · `/api` · `/.env` 같은 공격용 경로 없음). Host는 전부 `banking-agent.duckdns.org`였다. 새 인증서를 받은 이름은 공개 인증서 기록(Certificate Transparency)에 올라 크롤러가 몇 분 안에 찾아오는 것으로 보인다 (이 부분은 추정이고 확인하지 못했다). 상태는 303(로그인 이동), 200, 401(키 없이 `favicon.ico` 등), 308(http→https)이었다.
- 접근 키는 무작위 32자리 16진수이고 한 IP당 1분 20번으로 제한해서 무차별 대입은 현실적이지 않다. 로그인 시도(`POST /login`의 401)가 한 IP에서 몰리면 이 보고서의 IP별 요청 수에 나타난다.

## 8. 백업
상담 요청과 트레이스(`data/*.sqlite3`)는 서버에만 있다. 매일 새벽에 복사하고 최근 14개를 남긴다.
```bash
crontab -e     # 아래 한 줄을 추가
0 4 * * * /home/ubuntu/banking-agent/scripts/backup_data.sh
```
`scripts/backup_data.sh`는 같은 서버 안에 복사만 한다. 서버를 지우기 전에는 `backups/` 폴더를 내려받는다.

## 9. 끝낼 때
서버를 지우기 전에 `backups/`를 내려받는다. Oracle은 인스턴스를 **Terminate**하면서 부트 볼륨도 함께 지운다. 지운 뒤 콘솔의 Billing에서 요금이 0인지 본다.

## 서버에서 실제로 확인한 것 (2026-11-26, Oracle ARM 2 OCPU/12GB)
- `scripts/bootstrap.sh` 실행, `compose.yaml` + `compose.prod.yaml` 전체 기동(Ollama가 모델 2개를 내려받음), 색인 만들기, 밖에서 접속 · 접근 키 401 · 계산 API 0.13초 · 범위 밖 거절(모델 호출 0회)이 동작했다.
- **2 OCPU/12GB에서는 `/chat`을 쓸 수 없었다.** 7B 모델이 CPU 2코어에서 글자 생성 3.7토큰/초, 입력 처리 약 10토큰/초이고 모델을 메모리에 올리는 데 92초가 걸렸다. 한 질문에 모델이 두세 번 불려 앱의 모델 제한 시간(180초)을 넘겼다.
- **4 OCPU/24GB로 키운 뒤에는 `/chat`이 끝까지 동작하지만 한 질문에 4~5분이 걸린다.** 글자 생성 7.1토큰/초, 입력 처리 약 19토큰/초. 모델이 올라간 상태에서 서버 안에서 직접 부르면 228초, 밖에서 Caddy를 거치면 330초(HTTP 200, 답 정상)였다. 대화형으로 쓰기엔 너무 느려서 "답이 나온다"를 보이는 정도에 맞다. 더 줄이려면 코어가 더 많은 서버나 더 작은 모델이 필요하다.
- 처음에는 Caddy 대기(300초)에 걸려 밖에서 끊겼다. 그래서 프록시 대기를 600초로 늘렸고(`caddy/Caddyfile`), Ollama가 모델을 내리지 않게 `OLLAMA_KEEP_ALIVE=-1`을 넣었다(`compose.yaml`). 모델을 처음 올리는 데 약 91초가 걸리기 때문이다.

## API 모델로 서버 운영 (2026-11-26, 실제로 적용해 확인함)
CPU 서버에서 로컬 7B 모델은 한 질문에 4~5분이라, 서버만 OpenAI API 모델(`gpt-6-luna`)로 바꿨다. 질문과 도구 결과가 OpenAI로 나가는 설정이라 **서버 `.env`(권한 600)에만** 둔다.
```bash
# 서버 ~/banking-agent/.env에 추가 (키 값은 채팅 · 깃에 올리지 않는다)
LLM_PROVIDER=openai
LLM_ALLOW_EXTERNAL=1          # 두 번째 잠금: 이게 없으면 켜지지 않는다
OPENAI_API_KEY=...
LLM_MODEL=gpt-6-luna
LLM_TEMPERATURE=omit          # 이 모델은 temperature를 받지 않는다
LLM_DAILY_CALL_LIMIT=200      # 하루 모델 호출 상한 (질문 1개 = 약 2회). 넘으면 모델을 부르지 않는다
CHAT_LOG_DB=/app/data/chat_log.sqlite3   # (선택) 운영자용 상담 기록. 개인정보를 가려 저장하고 30일 뒤 지운다. 비우면 저장하지 않는다
docker compose -f compose.yaml -f compose.prod.yaml up -d --build
```
- 이미지가 `requirements-api.txt`(langchain-openai)를 설치해야 한다 (Dockerfile에 반영). 없으면 켜도 `ImportError`다.
- 확인: `curl http://<공개 IP>/health` → `provider: openai`, `model`, `llm_calls_today`, `llm_daily_limit`.
- **결과**: 약관 질문 7.7초, 계산 질문 4.5초(서버 밖에서 Caddy를 거쳐, 로컬 모델은 330초), 범위 밖 질문 0.1초(모델 호출 없음). 계산 결과 273,304원 일치. 사용량 카운터가 모델 호출 4회를 정확히 셌다.
- **끄기(로컬 모델로 복귀)**: `.env`에서 `LLM_PROVIDER` 줄을 지우고 `docker compose ... up -d`. 데모가 끝나면 `OPENAI_API_KEY` 줄도 지우고 키를 폐기하거나 교체한다.
- 임베딩과 검색은 계속 서버의 로컬 Ollama(bge-m3)가 하고, 모델에 들어가는 입력과 도구 결과만 OpenAI로 나간다 (전화번호 · 이메일 같은 모양은 보내기 전에 가린다).

## 은행별 금리 안내 (선택)
1. [금융상품한눈에](https://finlife.fss.or.kr/finlife/api/finlifeApiKey/list.do?menuNo=700034)에서 개인 인증키를 신청한다.
2. 서버 `~/banking-agent/.env`에 `FINLIFE_API_KEY=<인증키>`를 넣고 컨테이너를 다시 올린다. 키는 채팅 · 깃에 올리지 않는다.
3. `신한은행 예금 금리 알려줘`라고 물어 금리와 출처가 나오는지 본다.
- **끄기**: 값을 비우고 다시 올린다. 은행 되묻기도 함께 꺼지고 하나은행 『하나의 정기예금』만 안내한다.
- 하루 10,000번까지 부를 수 있다. 12개월 동안 쓰지 않으면 키가 삭제된다.

## 웹 검색 (선택)
다른 은행의 약관 · 적금 해지, 대출 · 카드의 일반 조건을 은행 공식 사이트에서 찾아 출처와 함께 답한다. **은행별 금리 안내(위)가 켜져 있어야 한다.**
1. [Tavily](https://tavily.com)에서 키를 만든다 (한 달 1,000번 무료).
2. 서버 `~/banking-agent/.env`에 `TAVILY_API_KEY=<키>`를 넣고 컨테이너를 다시 올린다. 하루 검색 횟수는 `WEB_SEARCH_DAILY_LIMIT`(기본 25)과 `WEB_SEARCH_USER_LIMIT`(기본 10)로 바꾼다.
3. 웹 검색 질문 하나는 모델을 2~4번 부른다. `LLM_DAILY_CALL_LIMIT`도 함께 정한다.
- 검색어(질문에서 뽑은 낱말, 개인정보 모양은 가림)와 은행 이름이 Tavily로 나간다. 찾은 글은 서버 메모리에 24시간만 두고, 트레이스에는 검색어와 주소만 남긴다.
- **끄기**: `TAVILY_API_KEY`를 비우고 다시 올린다.

## Mac 모델 연결 (선택)
웹 서버는 그대로 두고 답변을 쓰는 모델만 집에 있는 Mac(Qwen4)이 맡는다. Mac이 꺼졌거나, 다른 질문을 처리 중이거나, 답하다가 끊기면 API 모델이 답한다. **API 모델 설정(위)이 먼저 되어 있어야 한다.**
서버와 Mac은 Tailscale 사설 연결로만 이어지고 인터넷에 여는 포트는 없다. 규칙은 `app/local_model.py`에 있다.

1. **Mac의 모델 서버**: `bash scripts/mac_model/install.sh`. 접속 키를 `~/.config/banking-mac-model/key`에 만들고, 로그인할 때마다 자동으로 켜지게 등록한다. 끄기는 뒤에 `remove`를 붙인다.
2. **Mac의 Tailscale**: 앱에서 로그인한 뒤 모델 포트만 사설 연결에 연다. 관리 화면(Machines)에서 이 Mac의 `Disable key expiry`를 켠다 (아니면 몇 달 뒤 끊긴다).
   ```bash
   tailscale serve --bg --tcp 18081 tcp://127.0.0.1:18081
   tailscale ip -4                 # 아래 <Mac 주소>
   ```
3. **접근 범위**: 관리 화면의 Access controls를 아래로 바꾼다. 서버는 Mac의 모델 포트 하나에만 갈 수 있다. 다른 기기끼리도 쓰고 있었다면 그 규칙은 따로 남긴다.
   ```json
   {
     "tagOwners": {"tag:banking-server": ["autogroup:admin"]},
     "grants": [{"src": ["tag:banking-server"], "dst": ["<Mac 주소>"], "ip": ["tcp:18081"]}]
   }
   ```
4. **서버**: Settings → Keys에서 `tag:banking-server` 태그를 단 일회용 auth key를 만들어 서버 `.env`에 넣고 다시 올린다.
   ```bash
   COMPOSE_PROFILES=mac
   LOCAL_MODEL_URL=http://<Mac 주소>:18081/v1
   LOCAL_MODEL_KEY=<Mac의 ~/.config/banking-mac-model/key 내용>
   TS_AUTHKEY=<auth key>           # 연결된 뒤에는 지워도 된다
   ```
- **확인**: 질문을 한 뒤 `python -m app.traces stats`의 `답한 모델`에 `qwen4-35b-a3b`가 있으면 Mac이 답한 것이다. `/health`의 `local_model`은 설정했는지만 알려 준다.
- **끄기**: `.env`의 `LOCAL_MODEL_URL`을 비우고 다시 올린다. 그러면 API 모델만 쓴다.
- **한도**: `LLM_DAILY_CALL_LIMIT`는 실제 API 호출만 세고, 사용자별 한도는 어느 모델이 답하든 센다.
- **Mac 상태**: 전원을 연결하고 잠들지 않아야 한다. 덮개를 닫으려면 외부 모니터 · 키보드 · 마우스도 연결한다. 재부팅하면 로그인해야 모델이 켜진다.
- 서버의 Tailscale 컨테이너를 거친 연결은 아직 확인하지 못했다.

## 아직 못 본 것
- 4 OCPU/24GB보다 큰 서버(예: 8코어)에서의 `/chat` 응답 시간
- 서버에서 상담 요청 저장(`data/` 쓰기)


## 상담 기록 확인 (선택)

`.env`에 `CHAT_LOG_DB`를 넣고 다시 올리면 질문과 답이 서버 `data/chat_log.sqlite3`에 남는다 (전화번호 · 이메일 · 계좌번호 등은 가려서 저장, 기본 30일 보관 → `CHAT_LOG_DAYS`). 화면에는 보이지 않고 서버에서만 본다.

```bash
docker compose -f compose.yaml -f compose.prod.yaml exec api python -m app.history 20
```


## 서버 트레이스 보기 (선택, Langfuse)

같은 서버에 Langfuse를 따로 띄우고(`compose.langfuse.yaml`), api가 `compose.tracing.yaml`로 그쪽에 트레이스를 보낸다. 질문과 모델 입출력(약관 본문 포함)이 서버 밖으로 나가지 않는다. Langfuse 포트는 서버의 `127.0.0.1`에만 열린다. 저장되기 전에 전화번호 · 이메일 · 계좌번호 모양은 가린다(이름 · 주소 같은 서술형 정보는 못 가린다). 컨테이너가 6개 늘고 이미지가 수 GB다.

```bash
scripts/langfuse_env.sh                                                      # .env.langfuse 만들기 (한 번)
grep -E '^LANGFUSE_(PUBLIC|SECRET)_KEY=' .env.langfuse >> .env               # api에 넘길 키 두 줄만 .env에 붙인다
docker compose -f compose.langfuse.yaml --env-file .env.langfuse up -d
docker compose -f compose.yaml -f compose.prod.yaml -f compose.tracing.yaml up -d --build
```

보기: 내 컴퓨터에서 `ssh -L 3000:localhost:3000 <서버>`를 열어 두고 `http://localhost:3000`에 로그인한다 (`admin@banking.local`, 비밀번호는 서버 `.env.langfuse`의 `LANGFUSE_ADMIN_PASSWORD`).
끄기: 위 마지막 명령에서 `-f compose.tracing.yaml`을 빼고 다시 올린다.
이 뒤로는 배포할 때도 `-f compose.tracing.yaml`을 계속 붙여야 트레이스가 유지된다.

## 자동 배포 (CI/CD, GitHub Actions)

`main`에 push되고 시험(`pytest` · `eval/ci_gate.py`)이 통과하면 `.github/workflows/ci.yml`의 `deploy` 잡이 서버에 SSH로 들어가 `scripts/deploy.sh`를 실행합니다. PR에서는 서버에 닿지 않습니다.

`deploy.sh`가 하는 일: 서버의 현재 커밋을 기억 → `git merge --ff-only origin/main` → `docker compose -f compose.yaml -f compose.prod.yaml -f compose.tracing.yaml up -d --build` → `/health`가 2분 안에 오르는지 확인. **오르지 않으면 직전 커밋으로 되돌려 다시 빌드하고 잡을 실패 처리합니다**(GitHub에서 빨갛게 보임). 서버에만 있는 커밋이 있어 합칠 수 없을 때도 빌드하지 않고 멈춥니다. 스크립트는 CI가 표준입력으로 흘려 넣으므로 서버에 따로 둘 필요가 없습니다.

### 처음 한 번 설정 (직접 해야 하는 부분)

1. **배포 전용 SSH 키 만들기** (내 맥에서, 기존 `oracle_banking` 키를 재사용하지 않습니다)
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/banking_deploy -N "" -C "github-actions-deploy"
   ssh-copy-id -i ~/.ssh/banking_deploy.pub -o IdentityFile=~/.ssh/oracle_banking ubuntu@<공개 IP>
   ```
2. **서버 지문 받아 두기** (접속할 때마다 새로 받지 않고 이 값으로 고정합니다)
   ```bash
   ssh-keyscan -t ed25519 <공개 IP>
   ```
3. **GitHub 저장소 Settings → Secrets and variables → Actions**에 네 개 등록
   - `DEPLOY_SSH_KEY`: `~/.ssh/banking_deploy` 파일 내용 전체(개인 키)
   - `DEPLOY_HOST`: 서버 공개 IP
   - `DEPLOY_USER`: `ubuntu`
   - `DEPLOY_KNOWN_HOSTS`: 2번에서 나온 한 줄
4. **서버 상태 확인**: 서버의 `~/banking-agent`가 깃 저장소이고 `main`을 추적하며, 추적 파일을 직접 고치지 않았는지 확인합니다 (`git status`가 깨끗해야 함. `.env`와 `data/`는 추적 밖이라 그대로 둡니다).

### 막혔을 때
- 잡이 "헬스체크 실패"로 빨개지면 서버는 이미 이전 버전으로 돌아가 있습니다. 원인은 `docker compose logs api`로 보고 고쳐서 다시 push합니다.
- 자동 배포를 잠시 멈추려면 `ci.yml`의 `deploy` 잡 `if:` 앞에 `false &&`를 붙이거나 저장소의 Actions 탭에서 워크플로를 비활성화합니다.
- 수동 배포는 예전처럼 서버에서 `bash scripts/deploy.sh`로도 같은 순서가 실행됩니다.

### 확인 상태
스크립트의 배포 · 롤백 · 병합 불가 동작은 가짜 docker로 시험(`tests/test_deploy.py`)했고, 롤백 코드와 트레이스 덮개를 빼면 시험이 실패하는 것도 확인했습니다. **실제 서버에서도 확인했습니다** (2026-12-04, main push 한 번으로 시험 → 배포 잡이 모두 성공, 서버 커밋이 새 커밋으로 바뀌고 컨테이너 healthy, 공개 주소 `/health` 200). **롤백도 실서버에서 확인했습니다** (2026-12-07): 서버를 한 커밋 뒤(`7c71df6`)로 돌리고 `HEALTH_URL`을 틀린 주소로 둔 채 CI와 같은 방식(`bash -s < scripts/deploy.sh`)으로 두 번 실행했더니, 두 번 모두 `배포: 7c71df6 -> 654e1e5` → 빌드 → `헬스체크 실패: 7c71df6로 되돌립니다` → 다시 빌드, 종료 코드 1이었고 서버 커밋은 `7c71df6`, 컨테이너 healthy, 공개 `/health` 200이었습니다. 이후 정상 배포로 최신(`654e1e5`)을 복구했습니다. 한계: 깨진 코드를 올린 것이 아니라 틀린 헬스체크 주소로 실패를 흉내 냈고, GitHub Actions에서 실패 잡이 빨갛게 뜨는 화면은 보지 못했습니다.


## 계정 모드 켜기

기본은 꺼져 있다(접근 키 방식 그대로). 코드를 배포해도 서버 `.env`에 `ACCOUNTS_DB`가 없으면 동작이 바뀌지 않는다.

1. 서버 `.env`에 추가: `ACCOUNTS_DB=/app/data/accounts.sqlite3` (이력을 서버에 쌓으므로 `CHAT_LOG_DB`도 있어야 한다). 사용자별 호출 상한은 `USER_DAILY_CALL_LIMIT`(기본 30, 0이면 없음).
2. 다시 올린 뒤 운영자를 만든다 (비밀번호는 입력창에서 받고 화면에 남지 않는다):
   `docker compose -f compose.yaml -f compose.prod.yaml -f compose.tracing.yaml exec api python -m app.users create-admin <아이디>`
3. 초대 코드를 발급해 사용자에게 준다 (한 번만, 기본 7일): `... exec api python -m app.users invite --days 7`
4. 정지 · 비밀번호 재설정 · 목록: `... python -m app.users disable|set-password <아이디>` / `list`

되돌리기: `.env`에서 `ACCOUNTS_DB`를 빼고 다시 올리면 접근 키 방식으로 돌아간다. 계정 DB 파일은 그대로 남는다.

확인 상태: 시험(pytest)과 로컬 브라우저(가입 → 로그인 → 개발용 경로 403 → 로그아웃)로 확인했고, 2026-12-14에 운영 서버에서 켜서 확인했다(켜진 상태: 로그인 없이 `/`는 로그인 화면으로 이동, `/chat`은 401). `X-API-Key` 헤더는 계정 모드에서도 운영자 점검용으로 남는다.
