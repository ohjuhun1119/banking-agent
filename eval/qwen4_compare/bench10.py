"""qwen2.5:7b · Qwen4 3비트 · 4비트를 10문항으로 비교한다. 실행(레포 루트): .venv/bin/python eval/qwen4_compare/bench10.py [--smoke]
다운로드가 끝나길 기다린 뒤 모델을 하나씩 측정한다. 이미 끝난 모델은 건너뛴다. 결과: bench10_result.json, bench10_report.md"""
import atexit
import fcntl
import hashlib
import http.client
import json
import os
import re
import signal
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT.parent / "qwen4-bench"
os.environ["CHAT_REQUEST_TIMEOUT"] = "600"
os.environ["LANGSMITH_TRACING"] = "false"
sys.path[:0] = [str(ROOT), str(HERE)]
TURN_LIMIT, PORT = 600, 28081 if "--laptop" in sys.argv else 18081
SMOKE = "--smoke" in sys.argv
NOW = "--now" in sys.argv  # 다운로드를 기다리지 않고 qwen2.5만 따로 잰다
LAPTOP = "--laptop" in sys.argv  # 모델 서버는 랩 노트북, 앱 · 검색 · 채점은 Mac
SSH = ["-i", os.path.expanduser("~/.ssh/qwen_lab_ed25519"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"]
HOST = os.environ.get("QWEN_LAB_HOST", "")  # --laptop에서만 쓴다 (사용자@주소)
OLLAMA_PORT = 21434 if LAPTOP else 11434
STEM = "bench10_smoke" if SMOKE else "bench10_qwen25_now" if NOW else "bench10"
if LAPTOP:
    STEM = "bench10_laptop_smoke" if SMOKE else "bench10_laptop"
RESULT = HERE / (f"{STEM}.json" if SMOKE or NOW or LAPTOP else "bench10_result.json")
MODELS = {"qwen2.5-7b": None,
          "qwen4-3bit": ("UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
          "qwen4-4bit": ("UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")}


class TurnTimeout(BaseException):  # 앱의 except Exception에 삼켜지지 않게 BaseException
    pass


def alarm(*_):
    raise TurnTimeout


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def say(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def wired_mb(text):
    page = int(re.search(r"page size of (\d+)", text).group(1))
    return int(re.search(r"Pages wired down:\s+(\d+)", text).group(1)) * page / 1024 / 1024


def used_mb(text):
    """vm_stat의 wired + active + 압축 메모리. Metal이 잡은 GPU 메모리는 wired에 들어간다."""
    page = int(re.search(r"page size of (\d+)", text).group(1))
    keys = ("Pages wired down", "Pages active", "Pages occupied by compressor")
    return sum(int(re.search(rf"{k}:\s+(\d+)", text).group(1)) for k in keys) * page / 1024 / 1024


class Memory(threading.Thread):
    """맥 전체 사용 메모리를 10초마다 재서, 모델을 올리기 전보다 가장 많이 늘어난 양과 swap 최댓값을 남긴다."""

    def __init__(self):
        super().__init__(daemon=True)
        for m in ("qwen2.5:7b", "bge-m3"):
            sh("ollama", "stop", m)
        time.sleep(15)
        stat = sh("vm_stat")
        self.base, self.wired_base, self.peak, self.wired, self.swap, self.stop = used_mb(stat), wired_mb(stat), 0.0, 0.0, 0.0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            stat = sh("vm_stat")
            self.peak = max(self.peak, used_mb(stat) - self.base)
            self.wired = max(self.wired, wired_mb(stat) - self.wired_base)
            used = re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage"))
            self.swap = max(self.swap, float(used.group(1)) if used else 0)
            self.stop.wait(10)


def remote(script, timeout=900):
    """노트북에서 PowerShell 스크립트를 실행한다."""
    r = subprocess.run(["ssh", *SSH, HOST, "powershell -NoProfile -Command -"], input="$ProgressPreference='SilentlyContinue'\n" + script + "\n",
                       capture_output=True, text=True, errors="replace", timeout=timeout)
    if r.returncode:
        raise OSError(r.stderr[-300:])
    return r.stdout.strip()


class LaptopMemory(threading.Thread):
    """노트북의 사용 RAM과 GPU 메모리를 10초마다 읽어, 모델을 올리기 전보다 가장 많이 늘어난 양을 남긴다."""

    def __init__(self):
        super().__init__(daemon=True)
        remote('& "$env:LOCALAPPDATA\\Programs\\Ollama\\ollama.exe" stop qwen2.5:7b 2>$null; exit 0')
        time.sleep(15)
        loop = ('while($true){$o=Get-CimInstance Win32_OperatingSystem; $g=(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); '
                '"MEM $([int](($o.TotalVisibleMemorySize-$o.FreePhysicalMemory)/1024)) $g"; Start-Sleep 10}')
        self.proc = subprocess.Popen(["ssh", *SSH, HOST, f'powershell -NoProfile -Command "{loop.replace(chr(34), chr(92) + chr(34))}"'],
                                     stdout=subprocess.PIPE, text=True, errors="replace")
        self.base, self.gpu_base = self.read()
        self.peak, self.wired, self.swap, self.stop = 0.0, 0.0, 0.0, threading.Event()

    def read(self):
        for line in self.proc.stdout:
            if line.startswith("MEM "):
                return float(line.split()[1]), float(line.split()[2])
        return 0.0, 0.0

    def run(self):
        while True:
            ram, gpu = self.read()
            if not ram or self.stop.is_set():
                return
            self.peak, self.wired = max(self.peak, ram - self.base), max(self.wired, gpu - self.gpu_base)

    def join(self, timeout=None):
        self.proc.terminate()
        super().join(30)


def wait_download():
    lock = str(BENCH / ".download.lock")
    fails = 0
    while True:
        if subprocess.run(["lockf", "-t", "0", lock, "true"], capture_output=True).returncode:
            time.sleep(300)  # 다른 터미널에서 받는 중
            continue
        say("download.sh 실행 (남은 부분 받기 + SHA-256 확인)")
        with open(BENCH / "download.log", "a") as log:
            if subprocess.run(["bash", str(BENCH / "download.sh")], stdout=log, stderr=log).returncode == 0:
                return say("다운로드와 SHA-256 확인 완료")
        fails += 1
        if fails >= 3:
            raise RuntimeError("download.sh가 3번 실패했다. qwen4-bench/download.log를 확인한다")
        time.sleep(120)


def speed(base, model):
    import run_speed
    run_speed.once(base, model, "안녕하세요")  # 첫 호출(모델 올리기)은 버린다
    out = {}
    for name, prompt in run_speed.PROMPTS.items():
        rs = [run_speed.once(base, model, prompt) for _ in range(1 if SMOKE else 4)]
        out[name] = {k: round(st.median(r[k] for r in rs), 2) for k in ("prompt", "ttft", "tps", "read", "out")}
        out[name]["thought"] = any(r["thought"] for r in rs)
        say(name, out[name])
    return out


def agent_for(name):
    from app.graph import Agent
    if MODELS[name] is None:
        if not LAPTOP:
            return Agent()
        from langchain_ollama import ChatOllama
        from app import tool_calling as tc
        chat = ChatOllama(model="qwen2.5:7b", base_url=f"http://127.0.0.1:{OLLAMA_PORT}", temperature=0, num_ctx=tc.NUM_CTX, num_predict=tc.NUM_PREDICT,
                          client_kwargs={"timeout": 600})
        return Agent(model=chat.bind_tools(tc.tool_specs(tc.DEFAULT_VARIANT) + [tc.HANDOFF_SPEC]))
    from langchain_core.runnables import RunnableLambda
    from langchain_openai import ChatOpenAI
    from app import tool_calling as tc
    chat = ChatOpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="local", model="qwen4-35b-a3b", temperature=0, max_tokens=tc.NUM_PREDICT,
                      timeout=600, max_retries=0, reasoning_effort="none")
    return Agent(model=chat.bind_tools(tc.tool_specs(tc.DEFAULT_VARIANT) + [tc.HANDOFF_SPEC]) | RunnableLambda(tc._plain_text))


def quality(name):
    from eval.evaluate import grade
    raw = (HERE / "questions10.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (HERE / "questions10.sha256").read_text().split()[0], "문항이 바뀌었다"
    agent, rows = agent_for(name), []
    for q in json.loads(raw)[:1 if SMOKE else None]:
        turns = []
        for t in q["turns"]:
            t0 = time.time()
            signal.alarm(TURN_LIMIT)
            try:
                res = agent.ask(t["question"], f"{name}-{q['id']}", today=q["today"])
                g = grade({**t, "today": q["today"]}, res)
                turns.append({"question": t["question"], "answer": (res["answer"] or "")[:300], "error": res["error"], "trace": res["trace"], "grade": g, "sec": round(time.time() - t0, 1)})
            except TurnTimeout:
                turns.append({"question": t["question"], "error": f"{TURN_LIMIT}초 초과", "grade": {"behavior_ok": False}, "sec": TURN_LIMIT})
            finally:
                signal.alarm(0)
            say(q["id"], "OK" if turns[-1]["grade"]["behavior_ok"] else "NG", f"{turns[-1]['sec']}s", turns[-1]["error"] or "")
        rows.append({"id": q["id"], "category": q["category"], "turns": turns})
        yield rows


# 노트북 서버: setup.py가 만든 설정에 Mac과 같은 KV 형식(q8_0)만 더해 띄운다
LAPTOP_START = r'''
$t="$env:USERPROFILE\qwen-bench\PolyStrata\terminal"; $py="$env:USERPROFILE\qwen-bench\venv\Scripts\python.exe"
$c=Get-Content "$t\strata-qwen4-TAG.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$c.args=@($c.args)+@('--kv','q8_0'); $c.args_written=$c.args
[IO.File]::WriteAllText("$t\bench-TAG.json", ($c | ConvertTo-Json -Depth 8))
$cmd="cmd /c cd /d `"$t`" && `"$py`" serve\server.py --engine strata --config bench-TAG.json --host 127.0.0.1 --port 18081 > server-TAG.log 2>&1"
(Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine=$cmd}).ReturnValue
'''
LAPTOP_ALIVE = "[bool](Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'bench-.*[.]json' -and $_.Name -match 'python' })"
LAPTOP_STOP = "Get-CimInstance Win32_Process | Where-Object { ($_.Name -match 'python|cmd' -and $_.CommandLine -match 'bench-.*[.]json') -or $_.Name -match 'strata-poly' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; exit 0"


def remote_file(script):
    """여러 줄 스크립트는 stdin으로 넘기면 실행되지 않아 파일로 보낸다."""
    local = BENCH / "remote.ps1"
    local.write_text(script, encoding="utf-8-sig")
    subprocess.run(["scp", *SSH, "-q", str(local), f"{HOST}:qwen-bench/remote.ps1"], check=True, timeout=300)
    r = subprocess.run(["ssh", *SSH, HOST, "powershell -NoProfile -ExecutionPolicy Bypass -File qwen-bench\\remote.ps1"], capture_output=True, text=True, errors="replace", timeout=900)
    if r.returncode:
        raise OSError(r.stderr[-300:])
    return r.stdout.strip()


def server_ready():
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "안녕"}], "max_tokens": 8, "reasoning_effort": "none"}).encode()
    urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600).read()


def start_laptop_server(folder):
    tag = folder.lower()
    remote(LAPTOP_STOP)
    remote_file(LAPTOP_START.replace("TAG", tag))
    t0 = time.time()
    while time.time() - t0 < 1800:
        time.sleep(15)
        try:
            server_ready()
            return tag, round(time.time() - t0)
        except (OSError, http.client.HTTPException):
            if remote(LAPTOP_ALIVE) != "True":
                raise RuntimeError(f"노트북 서버가 종료됐다. qwen-bench/PolyStrata/terminal/server-{tag}.log")
    remote(LAPTOP_STOP)
    raise RuntimeError(f"30분 안에 서버가 답하지 않았다. server-{tag}.log")


def start_server(folder, gguf):
    if LAPTOP:
        return start_laptop_server(folder)
    sh("ollama", "stop", "qwen2.5:7b")
    log = open(BENCH / f"server-{folder}.log", "w")
    proc = subprocess.Popen(["bash", str(BENCH / "PolyStrata/terminal/tools/run-qwen4.sh"), "--model", str(BENCH / "models" / folder / gguf),
                             "--mode", "single-lossless", "--context", "8192", "--port", str(PORT)],
                            stdout=log, stderr=log, start_new_session=True, env={**os.environ, "POLYSTRATA_PKG_DIR": str(BENCH / "pkg")})
    t0 = time.time()
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "안녕"}], "max_tokens": 8, "reasoning_effort": "none"}).encode()
    while time.time() - t0 < 1800:
        if proc.poll() is not None:
            raise RuntimeError(f"서버가 종료됐다 (코드 {proc.returncode}). qwen4-bench/server-{folder}.log")
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600).read()
            return proc, round(time.time() - t0)
        except OSError:
            time.sleep(15)
    stop_server(proc)
    raise RuntimeError(f"30분 안에 서버가 답하지 않았다. qwen4-bench/server-{folder}.log")


def stop_server(proc):
    if LAPTOP:
        return remote(LAPTOP_STOP)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
    sh("pkill", "-9", "-f", "strata-poly")
    time.sleep(30)


def measure(name, result):
    entry = result[name] = {"started": time.strftime("%Y-%m-%d %H:%M"),
                            "power": remote("(Get-CimInstance Win32_Battery).BatteryStatus").replace("2", "AC") if LAPTOP else sh("pmset", "-g", "batt").split("\n")[0]}
    mem, proc = LaptopMemory() if LAPTOP else Memory(), None
    entry["base_mem_mb"] = round(mem.base)
    mem.start()
    try:
        if MODELS[name]:
            proc, entry["load_sec"] = start_server(*MODELS[name])
            entry["speed"] = speed(f"http://127.0.0.1:{PORT}/v1", "qwen4-35b-a3b")
        else:
            entry["speed"] = speed(f"http://127.0.0.1:{OLLAMA_PORT}/v1", "qwen2.5:7b")
        for rows in quality(name):
            entry["rows"] = rows
            entry["peak_mem_mb"], entry["peak_swap_mb"] = round(mem.peak), round(mem.swap)
            RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        entry["done"] = True
    except (Exception, TurnTimeout) as e:  # 한 모델이 실패해도 다음 모델은 잰다
        entry["failed"] = f"{type(e).__name__}: {e}"[:500]
        say(name, "실패:", entry["failed"])
    finally:
        mem.stop.set()
        mem.join()
        entry["peak_mem_mb"], entry["peak_swap_mb"], entry["peak_wired_mb"] = round(mem.peak), round(mem.swap), round(mem.wired)
        if proc:
            stop_server(proc)
        RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def report(result):
    def row(label, fn):
        cells = []
        for name in MODELS:
            try:
                cells.append(str(fn(result[name])))
            except (KeyError, ValueError, ZeroDivisionError):
                cells.append("-")
        return f"| {label} | " + " | ".join(cells) + " |"

    def turns(e):
        return [t for r in e["rows"] for t in r["turns"]]

    def score(e, key):
        return f"{sum(all(t['grade'].get(key) for t in r['turns']) for r in e['rows'])}/{len(e['rows'])}"

    lines = ["# qwen2.5:7b vs Qwen4-35B-A3B (3비트 UD-Q3_K_XL, 4비트 UD-IQ4_XS)", "",
             ("랩 노트북(RTX 5060 Laptop 8GB, RAM 32GB, Windows). 앱 · 검색 · 채점은 Mac. 메모리는 노트북 RAM 증가량, GPU 행은 GPU 메모리 증가량. " if LAPTOP else "Apple M5 24GB. ") + "Qwen4는 PolyStrata 가속 옵션 끔, 컨텍스트 8192, 생각 끔. qwen2.5는 Ollama. 모델은 한 번에 하나.", "",
             "| 지표 | " + " | ".join(MODELS) + " |", "| --- |" + " --- |" * len(MODELS),
             row("정답 (behavior_ok)", lambda e: score(e, "behavior_ok")),
             row("도구 선택 (tools_ok)", lambda e: score(e, "tools_ok")),
             row("점검 통과 (clean)", lambda e: score(e, "clean")),
             row("모델을 부른 턴", lambda e: f"{sum(bool(t['grade'].get('model_calls')) for t in turns(e))}/{len(turns(e))}"),
             row("답변 시간 중앙값(초)", lambda e: round(st.median(t["sec"] for t in turns(e)), 1)),
             row("답변 시간 최댓값(초)", lambda e: max(t["sec"] for t in turns(e)))]
    for p in ("짧은 입력", "긴 입력"):
        lines += [row(f"{p}: 생성 tok/s", lambda e: e["speed"][p]["tps"]), row(f"{p}: 첫 글자(초)", lambda e: e["speed"][p]["ttft"]),
                  row(f"{p}: 입력 처리 tok/s(어림)", lambda e: e["speed"][p]["read"])]
    lines += [row("RAM 증가 최댓값(GB)" if LAPTOP else "메모리 증가 최댓값(GB, 맥 전체)", lambda e: round(e["peak_mem_mb"] / 1024, 1)),
              row("GPU 메모리 증가 최댓값(GB)", lambda e: round(e["peak_wired_mb"] / 1024, 1)),
              row("측정 전 사용 메모리(GB)", lambda e: round(e["base_mem_mb"] / 1024, 1)),
              row("swap 최댓값(GB)", lambda e: round(e["peak_swap_mb"] / 1024, 1)),
              row("서버 시작까지(초)", lambda e: e["load_sec"]), row("전원", lambda e: e["power"]), row("실패", lambda e: e["failed"]), "",
              "- 문항: `questions10.json` (기존 5 + 유형별 다음 후보 5, 추가분은 결과를 보기 전에 정함). 턴마다 제한 600초.",
              "- 10문항은 한 문항이 10%p라서 작은 품질 차이는 구분할 수 없다.",
              "- 메모리는 노트북 전체 사용량의 증가분이다. 첫 글자 시간에는 SSH 터널 지연이 포함된다." if LAPTOP else "- 메모리는 맥 전체의 wired + active + 압축 증가량이라 다른 앱의 변동이 섞인다. 파일 캐시로만 잡힌 부분은 빠질 수 있다.",
              "- 측정 때 켜져 있던 다른 앱의 영향을 받는다."]
    (HERE / (f"{STEM}.md" if SMOKE or NOW or LAPTOP else "bench10_report.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    signal.signal(signal.SIGALRM, alarm)
    result = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() and not SMOKE else {}
    if LAPTOP:  # 노트북의 서버는 밖에 열지 않고 SSH 터널로만 접속한다
        tunnel = subprocess.Popen(["ssh", *SSH, "-N", "-o", "ExitOnForwardFailure=yes", "-L", f"{PORT}:127.0.0.1:18081", "-L", f"{OLLAMA_PORT}:127.0.0.1:11434", HOST])
        atexit.register(tunnel.terminate)
        time.sleep(5)
    elif not (SMOKE or NOW):
        wait_download()
    for name in ["qwen2.5-7b"] if SMOKE or NOW else MODELS:
        if result.get(name, {}).get("done"):
            continue
        say("=== 측정:", name)
        with open(BENCH / ".measure.lock", "w") as lock:  # Mac 측정과 노트북 측정이 겹치지 않게
            fcntl.flock(lock, fcntl.LOCK_EX)
            measure(name, result)
        report(result)
    say("BENCH10_END")


if __name__ == "__main__":
    assert used_mb("page size of 1048576 bytes Pages wired down: 1. Pages active: 2. Pages occupied by compressor: 3.") == 6
    main()
