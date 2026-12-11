"""Custom-tokenizer contract shared by Hugging Face and vLLM backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SMILES_OPEN = "[SMILES]"
SMILES_CLOSE = "[/SMILES]"
CONFORMER_OPEN = "[CONFORMER]"
CONFORMER_CLOSE = "[/CONFORMER]"
EXPECTED_CONFORMER_STOP_ID = 151672


class TokenContractError(ValueError):
    """The loaded tokenizer is not the frozen FSQ tokenizer."""


@dataclass(frozen=True)
class TokenContract:
    prompt_text: str
    prompt_ids: list[int]
    stop_token_id: int


def prompt_text(smiles: str) -> str:
    return f"{SMILES_OPEN}{smiles}{SMILES_CLOSE}"


def validate_custom_tokenizer(
    tokenizer: Any,
    *,
    expected_stop_id: int = EXPECTED_CONFORMER_STOP_ID,
) -> int:
    expected = {
        SMILES_OPEN: 151669,
        CONFORMER_OPEN: 151670,
        SMILES_CLOSE: 151671,
        CONFORMER_CLOSE: expected_stop_id,
    }
    actual = {token: int(tokenizer.convert_tokens_to_ids(token)) for token in expected}
    if actual != expected:
        raise TokenContractError(
            f"Tokenizer molecular-token IDs differ from the FSQ contract: {actual}"
        )
    if tokenizer.decode([expected_stop_id], skip_special_tokens=False) != CONFORMER_CLOSE:
        raise TokenContractError("Tokenizer cannot decode the [/CONFORMER] stop token")
    return expected_stop_id


def encode_prompt(tokenizer: Any, smiles: str) -> TokenContract:
    stop_id = validate_custom_tokenizer(tokenizer)
    text = prompt_text(smiles)
    ids = [int(value) for value in tokenizer.encode(text, add_special_tokens=False)]
    if tokenizer.decode(ids, skip_special_tokens=False) != text:
        raise TokenContractError("Custom tokenizer does not round-trip the generation prompt")
    return TokenContract(text, ids, stop_id)


def decode_token_stream(
    tokenizer: Any,
    prompt_ids: list[int],
    generated_ids: list[int],
) -> str:
    """Decode both sides with the custom tokenizer; engines never detokenize."""
    return tokenizer.decode(
        [int(value) for value in prompt_ids + generated_ids],
        skip_special_tokens=False,
    )
