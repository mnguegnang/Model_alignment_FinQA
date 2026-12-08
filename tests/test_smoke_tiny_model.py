"""
CPU smoke test of the GPU code paths with a tiny random Llama (no download):
SFT with checkpointing → simulated interruption → resume from the newest
checkpoint → generation through HFGenerator with the real stop logic.

Needs the pinned stack (trl >= 1.0) from the project .venv:  pytest -m smoke
"""

import pytest

pytestmark = pytest.mark.smoke

trl = pytest.importorskip("trl", minversion="1.0")
torch = pytest.importorskip("torch", minversion="2.4")


def _tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from src.data_formatting import apply_llama3_chat_template

    words = [
        "[UNK]",
        "user",
        "assistant",
        "<thought>",
        "</thought>",
        "Evidence:",
        "table_1",
        "Reasoning",
        "Steps:",
        "subtract(5829,",
        "5735)",
        "Question:",
        "change?",
        "</answer>",
        "<answer>",
        "abcdef",  # transformers' StopStringCriteria probes the vocab with this prefix
    ]
    vocab = {w: i for i, w in enumerate(words)}
    vocab.update(
        {
            "<|begin_of_text|>": 128000,
            "<|end_of_text|>": 128001,
            "<|start_header_id|>": 128006,
            "<|end_header_id|>": 128007,
            "<|eot_id|>": 128009,
        }
    )
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="[UNK]",
        eos_token="<|end_of_text|>",
        pad_token="<|end_of_text|>",
        bos_token="<|begin_of_text|>",
        additional_special_tokens=["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
    )
    apply_llama3_chat_template(tok)
    return tok


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=128256,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg)


def _trainer(tmp_path, max_steps, tok):
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from trl import SFTConfig, SFTTrainer

    from src.model_utils import special_token_peft_kwargs

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Question: change?"}], tokenize=False, add_generation_prompt=True
    )
    completion = "<thought> Evidence: table_1 Reasoning Steps: subtract(5829, 5735) </thought><|eot_id|>"
    rows = [{"prompt": prompt, "completion": completion}] * 16
    args = SFTConfig(
        output_dir=str(tmp_path / "out"),
        max_steps=max_steps,
        per_device_train_batch_size=2,
        save_strategy="steps",
        save_steps=2,
        save_total_limit=2,
        logging_steps=1,
        report_to="none",
        use_cpu=True,
        completion_only_loss=True,
        max_length=128,
        learning_rate=1e-3,
        seed=0,
    )
    peft = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM,
        **special_token_peft_kwargs([128009]),  # the production P2-4 config
    )
    return SFTTrainer(
        model=_tiny_model(), args=args, train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft
    )


def test_sft_checkpoint_resume_and_generate(tmp_path):
    from src.inference import HFGenerator
    from src.resume import last_checkpoint

    tok = _tiny_tokenizer()
    t1 = _trainer(tmp_path, 4, tok)
    t1.train()  # "interrupted" after 4 steps: checkpoint-4 exists
    ckpt = last_checkpoint(tmp_path / "out")
    assert ckpt and ckpt.endswith("checkpoint-4")

    t2 = _trainer(tmp_path, 6, tok)
    t2.train(resume_from_checkpoint=last_checkpoint(tmp_path / "out"))
    assert t2.state.global_step == 6
    assert last_checkpoint(tmp_path / "out").endswith("checkpoint-6")

    # P2-4: the output row of <|eot_id|> must actually be trained, and survive the merge
    init_row = _tiny_model().lm_head.weight[128009]
    trained_row = t2.model.get_base_model().get_output_embeddings().weight[128009].detach()
    assert not torch.allclose(trained_row, init_row)

    model = t2.model.eval()
    gens = HFGenerator(model, tok).generate("Question: change?", n=2, temperature=0.7, max_new_tokens=8)
    assert len(gens) == 2 and all(g.stop_reason in {"eot", "eos", "stop_string", "length"} for g in gens)
    merged = t2.model.merge_and_unload()
    assert torch.allclose(merged.lm_head.weight[128009], trained_row)
