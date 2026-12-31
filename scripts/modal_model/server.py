"""Qwen4를 Modal의 GPU에서 vLLM으로 띄운다. 질문이 없으면 꺼지고, 꺼져 있을 때 오는 요청은 503을 받으며 서버가 켜지기 시작한다. 실행(레포 루트):
  uvx modal run scripts/modal_model/server.py       모델 파일(약 60GB)을 Modal 저장 공간에 한 번 받는다 (GPU 없이)
  uvx modal deploy scripts/modal_model/server.py    서버를 올린다. GPU는 첫 요청이 올 때 켜진다
  uvx modal app stop banking-qwen4                  내린다
접속하려면 Modal의 Proxy Token이 있어야 한다. GPU를 바꾸려면 QWEN4_GPU=RTX-PRO-6000을 앞에 붙여 올린다."""
import os
import subprocess
import time
from pathlib import Path

import modal

MODEL, REVISION = "Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e"
NAME, PORT = "qwen4-35b-a3b", 8000             # NAME은 app/local_model.py와 같아야 한다
GPU = os.environ.get("QWEN4_GPU", "L40S")
IMAGE = "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"   # qwen4 태그 (2026-12-04). vLLM 0.36.0이 정식으로 나오면 바꾼다
ARGS = ["--trust-remote-code", "--served-model-name", NAME, "--host", "0.0.0.0", "--port", str(PORT), "--language-model-only", "--enable-prefix-caching", "--disable-flashinfer-autotune",
        "--max-model-len", "32768", "--max-num-seqs", "4", "--gpu-memory-utilization", "0.93", "--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4", "--logits-processors", "no_hanja:NoHanja"]

app = modal.App("banking-qwen4")
cache = modal.Volume.from_name("banking-qwen4-cache", version=2, create_if_missing=True)
CACHE_ENV = {"HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm", "FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer", "TRITON_CACHE_DIR": "/cache/triton"}
image = modal.Image.from_registry(IMAGE).entrypoint([]).run_commands("ln -sf /usr/bin/python3 /usr/local/bin/python").env({**CACHE_ENV, "HF_HUB_OFFLINE": "1", "QWEN4_GPU": GPU, "PYTHONPATH": "/opt/plugins"}).add_local_file(Path(__file__).with_name("no_hanja.py"), "/opt/plugins/no_hanja.py")
download_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub").env({**CACHE_ENV, "HF_XET_HIGH_PERFORMANCE": "1"})


@app.function(image=download_image, volumes={"/cache": cache}, cpu=4, memory=8192, timeout=3600)
def download():
    from huggingface_hub import snapshot_download
    print(snapshot_download(MODEL, revision=REVISION))
    cache.commit()


@app.local_entrypoint()
def main():
    download.remote()


# target_concurrency를 주지 않으면 한 대만 켜진다. max_containers=1로 막으면 교체할 때 새 서버를 못 띄운다 (Modal 안내)
@app.server(image=image, gpu=GPU, cpu=4, memory=40 * 1024, volumes={"/cache": cache}, port=PORT, scaledown_window=180, routing_region="us-west", startup_timeout=20 * 60, exit_grace_period=60)
class Qwen4:
    @modal.enter()
    def start(self):
        import urllib.request
        begin = time.monotonic()
        self.process = subprocess.Popen(["vllm", "serve", MODEL, "--revision", REVISION, *ARGS])
        while True:                                 # 켜지다 죽었는데 기다리면 GPU 요금만 나간다
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM이 {self.process.returncode}로 끝났습니다")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except OSError:
                time.sleep(1)
        print(f"READY {time.monotonic() - begin:.0f}s {GPU}", flush=True)

    @modal.exit()
    def stop(self):
        self.process.terminate()
