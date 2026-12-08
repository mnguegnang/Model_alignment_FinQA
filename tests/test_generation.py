import json

import pytest

from src.generation import REFUSAL_PHRASE, generation_kwargs, is_runaway, truncate_response, vote
from src.metrics import answers_match


class Tok:
    eos_token_id = 128001
    pad_token_id = 128001
    unk_token_id = None

    def convert_tokens_to_ids(self, t):
        return 128009


def test_no_repetition_penalty_and_stop_strings():
    kw = generation_kwargs(Tok(), 64)
    assert "repetition_penalty" not in kw  # P1-2
    assert kw["eos_token_id"] == [128001, 128009] and kw["stop_strings"] == ["</answer>"]
    assert kw["do_sample"] is False and "temperature" not in kw
    assert generation_kwargs(Tok(), 64, temperature=0.7)["temperature"] == 0.7


def test_truncate_v1_v2_refusal_runaway():
    v1 = "<thought>\nx\n</thought>\n<answer>\n94\n</answer>assistant\n\nmore"
    assert truncate_response(v1).endswith("</answer>") and is_runaway(v1)
    v2 = "<thought>\nEvidence: table_1\nReasoning Steps: subtract(1, 2)\n</thought>\nassistant\nnoise"
    assert truncate_response(v2).endswith("</thought>")
    ref = "<thought>\nEvidence: none\nReasoning Steps: none\n</thought>\n<answer>\n" + REFUSAL_PHRASE + "\n</answer>"
    assert truncate_response(ref + " junk").endswith("</answer>")
    assert not is_runaway(ref)


def test_vote_shares():
    assert vote(["1.0", "1.001", None, "5", "1"], answers_match) == ("1.0", 0.6)
    assert vote([None, None], answers_match) == (None, 0.0)
    assert vote([], answers_match) == (None, 0.0)


def test_fix_generation_config(tmp_path):
    from transformers import GenerationConfig

    from src.generation import fix_generation_config

    GenerationConfig(eos_token_id=128001, do_sample=True, temperature=0.6).save_pretrained(tmp_path)
    fix_generation_config(str(tmp_path))
    # save_pretrained drops default-valued fields (do_sample=False), so rebuild the object
    cfg = GenerationConfig.from_dict(json.loads((tmp_path / "generation_config.json").read_text()))
    assert cfg.eos_token_id == [128001, 128009] and cfg.do_sample is False and cfg.temperature is None


def test_fix_generation_config_refuses_hub_id():
    from src.generation import fix_generation_config

    with pytest.raises(NotADirectoryError):
        fix_generation_config("meta-llama/Meta-Llama-3-8B")
