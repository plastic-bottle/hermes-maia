"""A micro batch split into passes must stay within the token limit and train exactly as one pass."""

import pytest

from hermes_maia.train import split_passes


@pytest.mark.parametrize("lengths, limit", [
    ([300, 7000, 400, 12000], 24576),   # one long proof: it goes alone, the rest share a pass
    ([16384, 16000, 100, 90], 24576),   # two near the cap: one pass each
    ([5, 5, 5, 5], 20),                 # exactly at the limit: one pass, as nothing is padded
    ([30, 2, 1], 10),                   # a row over the limit still gets its own pass
])
def test_passes_cover_every_row_once_within_the_limit(lengths, limit):
    passes = split_passes(lengths, limit)
    assert sorted(i for p in passes for i in p) == list(range(len(lengths)))
    for p in passes:
        assert len(p) == 1 or len(p) * max(lengths[i] for i in p) <= limit
    if len(set(lengths)) == 1 and len(lengths) * max(lengths) <= limit:
        assert len(passes) == 1


def test_short_rows_are_not_padded_to_a_long_one():
    """Mixed data, such as one long proof among short answers, spent 44% of its tokens on padding."""
    assert split_passes([200, 6000, 250, 220], 24576) == [[1], [2, 3, 0]]  # although one pass would fit


def tiny_llama(transformers):
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=64))


def tiny_qwen_vl(transformers):
    """The class Qwen3.8-27B trains as: it refuses the token count that split passes rely on."""
    text = dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=2, head_dim=8, layer_types=["linear_attention", "full_attention"],
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8)
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16)
    return transformers.Qwen3_5ForConditionalGeneration(transformers.Qwen3_5Config(
        text_config=text, vision_config=vision))


@pytest.mark.parametrize("make_model", [tiny_llama, tiny_qwen_vl])
def test_split_passes_give_the_same_update_as_one_pass(tmp_path, make_model):
    """Plain SGD, so the change in the LoRA weights is the gradient itself."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from hermes_maia.train import Collator, build_trainer

    gen = torch.Generator().manual_seed(0)
    examples = []
    for n in range(6, 14):  # 4 rows of at least 6 tokens exceed the limit of 16: every micro batch splits
        ids = torch.randint(1, 64, (n,), generator=gen).tolist()
        examples.append({"input_ids": ids, "labels": [-100] * 3 + ids[3:]})

    def run(limit):
        torch.manual_seed(0)
        model = peft.get_peft_model(make_model(transformers), peft.LoraConfig(
            r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        args = transformers.TrainingArguments(
            output_dir=str(tmp_path / str(limit)), per_device_train_batch_size=4, gradient_accumulation_steps=2,
            max_steps=1, learning_rate=1.0, optim="sgd", lr_scheduler_type="constant", use_cpu=True,
            save_strategy="no", report_to="none", remove_unused_columns=False, dataloader_num_workers=0, seed=0)
        out = build_trainer(limit, model=model, args=args, train_dataset=examples,
                            data_collator=Collator(0)).train()
        return out.training_loss, {k: v.detach().clone() for k, v in model.named_parameters() if "lora_B" in k}

    loss_one, weights_one = run(10_000)  # never splits
    loss_split, weights_split = run(16)
    assert loss_split == pytest.approx(loss_one, rel=1e-5)
    assert any(w.abs().sum() > 0 for w in weights_one.values())
    for k, w in weights_one.items():
        torch.testing.assert_close(weights_split[k], w, rtol=1e-4, atol=1e-6)
