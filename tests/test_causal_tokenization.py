"""Causal boundaries and batching, using a local tokenizer with real BPE merges."""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, processors
from transformers import PreTrainedTokenizerFast

from data.inject import tokenize_inject_pair
from data.utils import (
    preprocess_chat_instance,
    preprocess_pretraining_instance,
    tokenize_causal_pair,
)
from trainer.edit.base import EditRequest
from trainer.edit.ft import FTEditor


@pytest.fixture
def tokenizer():
    tokens = [chr(i) for i in range(32, 127)] + ["\n", "<bos>", "<unk>"]
    tokens += [":T", ":Th", ":The"]
    vocab = {token: index for index, token in enumerate(tokens)}
    backend = Tokenizer(
        models.BPE(
            vocab=vocab,
            merges=[(":", "T"), (":T", "h"), (":Th", "e")],
            unk_token="<unk>",
        )
    )
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", vocab["<bos>"])]
    )
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="~",
        pad_token="~",
        unk_token="<unk>",
        model_max_length=512,
    )


def decode_labels(tokenizer, example):
    labels = example["labels"]
    return tokenizer.decode(labels[labels != -100], skip_special_tokens=False)


def test_pair_preserves_generation_prefix_across_bpe_merge(tokenizer):
    prompt, response = "Who?\nAnswer:", "The chorus."
    before = tokenizer(prompt)["input_ids"]
    merged = tokenizer(prompt + response)["input_ids"]
    assert merged[: len(before)] != before  # This tokenizer reproduces the bug.
    prompt_ids, response_ids = tokenize_causal_pair(tokenizer, prompt, response)
    assert prompt_ids == before
    assert tokenizer.decode(response_ids) == response
    assert tokenizer.bos_token_id not in response_ids
    assert tokenizer.decode(prompt_ids + response_ids) == "<bos>" + prompt + response


def test_pair_accepts_tensor_returning_tokenizer():
    class TensorTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[ord(char) for char in text]])}

    assert tokenize_causal_pair(TensorTokenizer(), "A", "BC") == ([65], [66, 67])


def test_injection_preserves_answer_and_real_eos_equal_to_pad(tokenizer):
    prompt, response = "Who?\nAnswer:", "The chorus.~"
    result = tokenize_inject_pair(
        prompt, prompt + response, tokenizer=tokenizer, max_length=128
    )
    assert (
        result["input_ids"][: result["prompt_length"]].tolist()
        == tokenizer(prompt)["input_ids"]
    )
    assert decode_labels(tokenizer, result) == response
    assert result["labels"][-1] == tokenizer.pad_token_id
    assert result["attention_mask"].all()


def test_injection_does_not_shorten_prompt_to_fit_answer(tokenizer):
    prompt = "Who?\nAnswer:"
    prompt_length = len(tokenizer(prompt)["input_ids"])
    result = tokenize_inject_pair(
        prompt,
        prompt + "The chorus.",
        tokenizer=tokenizer,
        max_length=prompt_length + 3,
    )
    assert result["prompt_length"] == prompt_length
    assert decode_labels(tokenizer, result) == "The"
    with pytest.raises(ValueError, match="complete prompt"):
        tokenize_inject_pair(
            prompt,
            prompt + "The chorus.",
            tokenizer=tokenizer,
            max_length=prompt_length,
        )


def test_injection_rejects_missing_prefix_or_response(tokenizer):
    with pytest.raises(ValueError, match="generation prompt"):
        tokenize_inject_pair("ABC", "XYZ", tokenizer=tokenizer, max_length=128)
    with pytest.raises(ValueError, match="no response"):
        tokenize_inject_pair("ABC", "ABC", tokenizer=tokenizer, max_length=128)


def test_plain_text_first_token_cannot_be_predicted_from_padding(tokenizer):
    # No BOS means the first token has no causal predecessor, padded or not.
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="$A"
    )
    result = tokenize_inject_pair("", "ABCD", tokenizer=tokenizer, max_length=128)
    assert result["labels"][0] == -100
    assert decode_labels(tokenizer, result) == "BCD"


def test_chat_strings_and_lists_preserve_same_boundary(tokenizer):
    template = {
        "apply_chat_template": False,
        "user_start_tag": "",
        "user_end_tag": "\n",
        "asst_start_tag": "Answer:",
        "asst_end_tag": "",
    }
    result = preprocess_chat_instance(tokenizer, template, "Who?", "The chorus.", 128)
    listed = preprocess_chat_instance(
        tokenizer, template, ["Who?"], ["The chorus."], 128
    )
    torch.testing.assert_close(result["input_ids"], listed["input_ids"])
    assert decode_labels(tokenizer, result) == "The chorus.~"
    assert result["input_ids"].tolist().count(tokenizer.bos_token_id) == 1
    with pytest.raises(ValueError, match="paired"):
        preprocess_chat_instance(tokenizer, template, ["Who?"], [], 128)


def test_chat_template_special_tokens_are_not_added_twice(tokenizer):
    tokenizer.chat_template = (
        "{{ bos_token }}"
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}{{ message['content'] }}\nAnswer:"
        "{% else %}{{ message['content'] }}{{ eos_token }}{% endif %}"
        "{% endfor %}"
    )
    template = {"apply_chat_template": True}
    result = preprocess_chat_instance(tokenizer, template, "Who?", "The chorus.", 128)
    generation = preprocess_chat_instance(
        tokenizer, template, "Who?", "The chorus.", 128, predict_with_generate=True
    )
    length = len(generation["input_ids"])
    torch.testing.assert_close(result["input_ids"][:length], generation["input_ids"])
    assert result["input_ids"].tolist().count(tokenizer.bos_token_id) == 1
    assert decode_labels(tokenizer, result) == "The chorus.~"


def test_chat_prompt_overflow_raises_without_mask_only_training(tokenizer):
    template = {
        "apply_chat_template": False,
        "user_start_tag": "",
        "user_end_tag": "\n",
        "asst_start_tag": "Answer:",
        "asst_end_tag": "",
    }
    with pytest.raises(ValueError, match="complete prompt"):
        preprocess_chat_instance(tokenizer, template, "Who?", "The chorus.", 4)


def test_pretraining_prefix_and_content_keep_first_answer_token(tokenizer):
    result = preprocess_pretraining_instance(
        tokenizer, "Who?\nAnswer:", "The chorus.", 128
    )
    generation = preprocess_pretraining_instance(
        tokenizer, "Who?\nAnswer:", "The chorus.", 128, predict_with_generate=True
    )
    assert decode_labels(tokenizer, result) == "The chorus."
    assert (
        result["input_ids"][: len(generation["input_ids"])].tolist()
        == generation["input_ids"].tolist()
    )


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_ft_mixed_length_batch_only_supervises_targets(tokenizer, padding_side):
    tokenizer.padding_side = padding_side
    editor = SimpleNamespace(
        tokenizer=tokenizer,
        _input_device=lambda: torch.device("cpu"),
        _safe_max_length=lambda: 128,
    )
    requests = [
        EditRequest(prompt="Who?", subject="x", target_new="The chorus."),
        EditRequest(
            prompt="Who composed this particular song?", subject="y", target_new="John."
        ),
    ]
    batch = FTEditor._build_batch(editor, requests)
    for i, request in enumerate(requests):
        assert decode_labels(tokenizer, {"labels": batch["labels"][i]}) == (
            " " + request.target_new
        )
        assert (batch["labels"][i][batch["attention_mask"][i] == 0] == -100).all()
        single = FTEditor._build_batch(editor, [request])
        assert batch["input_ids"][i][batch["attention_mask"][i].bool()].tolist() == (
            single["input_ids"][0].tolist()
        )


def test_ft_prompt_overflow_is_not_a_silent_zero_loss(tokenizer):
    editor = SimpleNamespace(
        tokenizer=tokenizer,
        _input_device=lambda: torch.device("cpu"),
        _safe_max_length=lambda: 3,
    )
    with pytest.raises(ValueError, match="no target"):
        FTEditor._build_batch(
            editor, [EditRequest(prompt="Who?", subject="x", target_new="The chorus.")]
        )
