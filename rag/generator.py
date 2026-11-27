"""Local Hugging Face causal LM (CPU float32, or GPU 4-bit on Colab)."""
from __future__ import annotations

import threading


class Generator:
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name, self.max_new = cfg["model"], cfg["max_new_tokens"]
        self.tok = AutoTokenizer.from_pretrained(self.name)
        kw: dict = {}
        if torch.cuda.is_available():
            kw["device_map"] = "auto"
            if cfg.get("load_4bit"):
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            else:
                kw["torch_dtype"] = torch.float16
        else:
            kw["torch_dtype"] = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.name, **kw).eval()

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def _inputs(self, messages):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(prompt, return_tensors="pt").to(self.model.device)

    def _gen_kwargs(self, inputs, **extra):
        return dict(**inputs, max_new_tokens=self.max_new, do_sample=False,
                    pad_token_id=self.tok.eos_token_id, **extra)

    def generate(self, messages) -> str:
        inputs = self._inputs(messages)
        with self.torch.inference_mode():
            out = self.model.generate(**self._gen_kwargs(inputs))
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def stream(self, messages):
        from transformers import TextIteratorStreamer
        inputs = self._inputs(messages)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)

        def run():
            with self.torch.inference_mode():
                self.model.generate(**self._gen_kwargs(inputs, streamer=streamer))

        th = threading.Thread(target=run, daemon=True)
        th.start()
        text = ""
        for piece in streamer:
            text += piece
            yield text.strip()
        th.join()
