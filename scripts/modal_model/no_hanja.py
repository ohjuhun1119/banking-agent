"""vLLM 안에서 한자 · 가나가 든 토큰을 고르지 못하게 한다. 요청마다 약 5만 9천 개의 번호를 보내지 않아도 된다. 여러 토큰으로 쪼개 쓰는 드문 한자는 막지 못한다(app/answer_check.py가 거른다)."""
import re

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")      # app/answer_check.py와 같은 범위


def banned(vocab: dict) -> list[int]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]     # GPT-2 방식 어휘집: 바이트를 글자로 바꿔 적어 두었다
    byte = {chr(n): n for n in printable} | {chr(256 + i): n for i, n in enumerate(n for n in range(256) if n not in printable)}
    return sorted(i for word, i in vocab.items() if all(ch in byte for ch in word) and FOREIGN.search(bytes(byte[ch] for ch in word).decode("utf-8", "ignore")))


class NoHanja(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        import torch
        from transformers import AutoTokenizer
        config = vllm_config.model_config
        ids = banned(AutoTokenizer.from_pretrained(config.tokenizer, revision=config.revision, trust_remote_code=True).get_vocab())
        assert len(ids) > 50_000, len(ids)        # 어휘집 형식이 바뀌어 조용히 안 막히는 일을 막는다
        print("NoHanja", len(ids), flush=True)
        self.ids = torch.tensor(ids, device=req_states.device)

    def apply(self, logits, ctx):
        return logits.index_fill_(-1, self.ids, float("-inf"))
