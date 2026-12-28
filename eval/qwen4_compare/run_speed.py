"""OpenAI 호환 스트리밍으로 속도를 잰다. 실행: python eval/qwen4_compare/run_speed.py <base_url> <모델> [반복 수]
첫 글자까지 걸린 시간, 생성 tps, 입력 처리 tps(입력 토큰 / 첫 글자 시간, 어림값)를 낸다. 매번 앞머리를 바꿔 프롬프트 캐시를 피한다."""
import json
import statistics as st
import subprocess
import sys
import time
import urllib.request
import uuid

LONG = "정기예금은 약정한 기간 동안 맡기고 만기에 이자를 받는 상품이다. 중도에 해지하면 약정보다 낮은 이율이 적용된다. "
PROMPTS = {"짧은 입력": "정기예금과 적금의 차이를 자세히 설명해 주세요.", "긴 입력": LONG * 70 + "\n위 내용을 바탕으로 정기예금을 자세히 설명해 주세요."}


def once(base, model, prompt):
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 200, "temperature": 0,
            "reasoning_effort": "none", "messages": [{"role": "user", "content": f"[{uuid.uuid4().hex[:8]}] {prompt}"}]}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer local"})
    t0, first, last, usage, thought = time.perf_counter(), None, None, None, False
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            thought |= bool(delta.get("reasoning_content") or delta.get("reasoning"))
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                last = time.perf_counter()
                first = first or last
    n, p = usage["completion_tokens"], usage["prompt_tokens"]
    return {"ttft": first - t0, "tps": (n - 1) / (last - first), "prompt": p, "out": n, "read": p / (first - t0), "thought": thought}


def main(base, model, repeat=4):
    swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    print("swap 전:", swap())
    once(base, model, "안녕하세요")
    for name, prompt in PROMPTS.items():
        rs = [once(base, model, prompt) for _ in range(repeat)]
        med = lambda k: st.median(r[k] for r in rs)
        print(f"{name}: 입력 {med('prompt'):.0f}토큰, 첫 글자 {med('ttft'):.2f}초, 생성 {med('tps'):.1f} tok/s ({min(r['tps'] for r in rs):.1f}~{max(r['tps'] for r in rs):.1f}), "
              f"입력 처리 약 {med('read'):.0f} tok/s, 출력 {med('out'):.0f}, 생각 {any(r['thought'] for r in rs)}", flush=True)
    print("swap 후:", swap())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
