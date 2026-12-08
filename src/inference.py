"""
Generation backends shared by preference sampling (01) and evaluation (05).

HFGenerator  — transformers generate; one prompt at a time, n samples via
               num_return_sequences. Grammar (P1-4) is checked after decoding:
               a violating output is kept for analysis and scored as abstention.
VLLMGenerator — vLLM offline engine; grammar is enforced during decoding with
               structured outputs (regex). Needs a merged model directory.

Each call returns Generation records that keep the raw text, whether the
model emitted <|eot_id|> (P2-4 acceptance), and the stop reason.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.generation import LLAMA3_EOS_IDS, STOP_STRINGS, generation_kwargs


@dataclass
class Generation:
    text: str
    stop_reason: str  # eot | eos | stop_string | length
    n_new_tokens: int


class HFGenerator:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.stop_ids = set(generation_kwargs(tokenizer, 1)["eos_token_id"])
        self.eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")

    def generate(
        self,
        prompt: str,
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 384,
        regex: str | None = None,
    ) -> list[Generation]:
        import torch

        from src.model_utils import chat_input_ids

        input_ids = chat_input_ids(self.tok, prompt, self.model.device)
        kwargs = generation_kwargs(self.tok, max_new_tokens, temperature)
        if n > 1:
            kwargs["num_return_sequences"] = n
        with torch.no_grad():
            out = self.model.generate(input_ids, attention_mask=torch.ones_like(input_ids), **kwargs)
        gens: list[Generation] = []
        for seq in out:
            new = seq[input_ids.shape[1] :].tolist()
            # Cut at the first stop token: later positions are padding (pad == eos here).
            first_stop = next((i for i, t in enumerate(new) if t in self.stop_ids), None)
            stop_tok = new[first_stop] if first_stop is not None else None
            if first_stop is not None:
                new = new[: first_stop + 1]
            text = self.tok.decode(new, skip_special_tokens=True)
            if stop_tok == self.eot_id:
                reason = "eot"
            elif stop_tok is not None:
                reason = "eos"
            elif any(s in text for s in STOP_STRINGS):
                reason = "stop_string"
            else:
                reason = "length"
            gens.append(Generation(text=text, stop_reason=reason, n_new_tokens=len(new)))
        return gens


class VLLMGenerator:
    """vLLM offline engine (vllm 0.34: SamplingParams(structured_outputs=StructuredOutputsParams(regex=...)))."""

    def __init__(self, model_dir: str, max_model_len: int = 4096, gpu_memory_utilization: float = 0.85):
        from vllm import LLM

        from src.model_utils import load_tokenizer, local_snapshot

        self.tok = load_tokenizer(model_dir)
        self.llm = LLM(
            model=local_snapshot(model_dir),
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )

    def generate(
        self,
        prompt: str,
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 384,
        regex: str | None = None,
    ) -> list[Generation]:
        from vllm import SamplingParams

        try:
            from vllm.sampling_params import StructuredOutputsParams
        except ImportError:  # pragma: no cover - layout differs across vLLM releases
            from vllm import StructuredOutputsParams  # type: ignore[no-redef]

        chat = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        params = SamplingParams(
            n=n,
            temperature=temperature,
            max_tokens=max_new_tokens,
            stop_token_ids=list(LLAMA3_EOS_IDS),
            stop=list(STOP_STRINGS),
            include_stop_str_in_output=True,
            structured_outputs=StructuredOutputsParams(regex=regex) if regex else None,
        )
        result = self.llm.generate([chat], params)[0]
        gens = []
        for o in result.outputs:
            if o.finish_reason == "length":
                reason = "length"
            elif o.stop_reason == 128009:
                reason = "eot"
            elif isinstance(o.stop_reason, str):
                reason = "stop_string"
            else:
                reason = "eos"
            gens.append(Generation(text=o.text, stop_reason=reason, n_new_tokens=len(o.token_ids)))
        return gens


def parse_evidence_line(text: str, visible: list[str]) -> list[str]:
    """P3-1 step 1 output → visible ids only (unknown ids are dropped)."""
    from src.metrics import extract_evidence_ids

    ids = extract_evidence_ids(text if "Evidence:" in text else "Evidence: " + text) or []
    vis = set(visible)
    return [i for i in ids if i in vis]
