"""A tiny random-weight Qwen2 inside the real ModelRunner, for CI.

Two layers, hidden size 64, a byte-level tokenizer (256 bytes + EOS + PAD):
every engine, the paged KV store, the batched states and the HTTP service
run their real code paths against it in milliseconds, with no download.
Outputs are gibberish but deterministic, which is all an equivalence or
scheduling test needs. The 0.5B RUN_SLOW oracles remain the check on a real
checkpoint.
"""

from __future__ import annotations

import torch

EOS, PAD = 256, 257


class ByteTokenizer:
    eos_token_id = EOS
    pad_token_id = PAD
    all_special_ids = [EOS, PAD]

    def __len__(self):
        return 258

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        return {"input_ids": list(str(text).encode("utf-8"))}

    def decode(self, ids, skip_special_tokens=True):
        data = bytes(int(i) for i in ids if int(i) < 256)
        return data.decode("utf-8", errors="replace")

    def get_vocab(self):
        return {f"<{i}>": i for i in range(258)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def tiny_runner(seed: int = 0, layers: int = 2):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from server.model import ModelRunner

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=258,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        eos_token_id=EOS,
        pad_token_id=PAD,
        # wide init so greedy outputs vary with context (at the default 0.02
        # a random model repeats one token, which hides position/cache bugs)
        initializer_range=0.5,
    )
    r = ModelRunner.__new__(ModelRunner)
    r.pipeline = False
    r.device = "cpu"
    r.dtype = torch.float32
    r.tokenizer = ByteTokenizer()
    r.model = Qwen2ForCausalLM(cfg).eval()
    r.eos_id = EOS
    r.model_name = "tiny-qwen2"
    r.quant = None
    r.quant_report = None
    return r
