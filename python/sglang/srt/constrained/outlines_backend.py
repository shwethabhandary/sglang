# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Constrained decoding with outlines backend."""

import json
import logging
from typing import Dict, Optional, Union

import interegular
import torch
from outlines.fsm.guide import RegexGuide
from outlines.models.transformers import TransformerTokenizer
from pydantic import BaseModel

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
)
from sglang.srt.constrained.json_schema_validation import (
    validate_outlines_json_schema,
)

try:
    from outlines.fsm.json_schema import build_regex_from_schema
except ImportError:
    from outlines_core.fsm.json_schema import build_regex_from_schema


logger = logging.getLogger(__name__)


class OutlinesGrammar(BaseGrammarObject):
    copy_is_independent = True

    def __init__(self, guide: RegexGuide) -> None:
        super().__init__()
        self.guide = guide
        self.state = 0
        self.state_history: list[int] = []
        self._eos_token_id = self._extract_eos_token_id(guide)

    @staticmethod
    def _extract_eos_token_id(guide: RegexGuide) -> Optional[int]:
        eos_tensor = getattr(guide, "eos_tensor", None)
        if isinstance(eos_tensor, torch.Tensor) and eos_tensor.numel() == 1:
            return int(eos_tensor.item())
        eos_token_id = getattr(guide, "eos_token_id", None)
        if isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool):
            return eos_token_id
        return None

    def _is_final_state(self, state: int) -> bool:
        is_final = getattr(self.guide, "is_final_state", None)
        return bool(is_final(state)) if callable(is_final) else False

    def accept_token(self, token: int):
        if self.finished:
            return
        next_state = self.guide.get_next_state(self.state, token)
        if next_state == -1:
            # RegexGuide returns -1 both for a valid EOS transition out of a
            # final state and for a rejected token. Allow EOS from a final
            # state, and reject everything else without mutating state so
            # speculative tree traversal can prune and roll back cleanly.
            if (
                self._eos_token_id is not None
                and token == self._eos_token_id
                and (self.state == -1 or self._is_final_state(self.state))
            ):
                self.state_history.append(self.state)
                self.state = -1
                return
            raise ValueError(f"Token {token} not accepted in state {self.state}")
        self.state_history.append(self.state)
        self.state = next_state

    def rollback(self, k: int) -> None:
        if k <= 0:
            return
        if k > len(self.state_history):
            raise ValueError(
                f"Cannot rollback {k} tokens; only {len(self.state_history)} in history"
            )
        self.state = self.state_history[-k]
        del self.state_history[-k:]
        self.finished = False

    def is_terminated(self) -> bool:
        return self.finished or self.state == -1

    def try_accept_tokens(self, tokens: list[int]) -> bool:
        if self.is_terminated():
            return False
        state = self.state
        visited: list[int] = []
        for token in tokens:
            # RegexGuide reports a rejected token as the dead state -1, not an error.
            next_state = self.guide.get_next_state(state, token)
            if next_state == -1:
                return False
            visited.append(state)
            state = next_state
        self.state_history.extend(visited)
        self.state = state
        return True

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        return torch.zeros(batch_size, vocab_size, dtype=torch.bool, device=device)

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        vocab_mask.fill_(False)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        tokens = torch.as_tensor(
            self.guide.get_next_instruction(self.state).tokens, dtype=torch.int64
        ).to(vocab_mask.device, non_blocking=True)
        vocab_mask = vocab_mask[idx]
        vocab_mask.fill_(1)
        vocab_mask.scatter_(0, tokens, torch.zeros_like(tokens, dtype=torch.bool))

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor):
        logits.masked_fill_(vocab_mask, float("-inf"))

    def copy(self):
        return OutlinesGrammar(self.guide)


class OutlinesGrammarBackend(BaseGrammarBackend):
    def __init__(
        self,
        tokenizer,
        whitespace_pattern: str | None,
        cache_limit_bytes: int | None = None,
    ):
        super().__init__(cache_limit_bytes=cache_limit_bytes)

        try:
            self.outlines_tokenizer = TransformerTokenizer(tokenizer)
        except AttributeError:
            # FIXME: tmp fix for chatglm2 & chatglm3 (pad_token_id=0)
            origin_pad_token_id = tokenizer.pad_token_id

            def fset(self, value):
                self._value = value

            type(tokenizer).pad_token_id = property(
                fget=type(tokenizer).pad_token_id.fget, fset=fset
            )
            self.outlines_tokenizer = TransformerTokenizer(tokenizer)
            self.outlines_tokenizer.tokenizer.pad_token_id = origin_pad_token_id
            self.outlines_tokenizer.pad_token_id = origin_pad_token_id
            self.outlines_tokenizer.pad_token = (
                self.outlines_tokenizer.tokenizer.pad_token
            )
            self.outlines_tokenizer.vocabulary = (
                self.outlines_tokenizer.tokenizer.get_vocab()
            )
        self.whitespace_pattern = whitespace_pattern

    @staticmethod
    def set_token_filter(
        vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        # True masks a token out in this backend's boolean mask.
        row = vocab_mask[batch_idx]
        if reset_vocab_mask:
            row.fill_(is_allowed)
        row[token_ids] = not is_allowed

    def _compile_regex(self, regex: str) -> BaseGrammarObject:
        try:
            if hasattr(RegexGuide, "from_regex"):
                # outlines >= 0.1.1
                guide = RegexGuide.from_regex(regex, self.outlines_tokenizer)
            else:
                # outlines <= 0.0.46
                guide = RegexGuide(regex, self.outlines_tokenizer)
        except interegular.patterns.InvalidSyntax as e:
            logger.error(f"Hit invalid regex schema: {regex=}, {e=}")
            return InvalidGrammarObject(str(e))

        return OutlinesGrammar(guide)

    def dispatch_ebnf(self, key_string: str):
        return super().dispatch_ebnf(key_string)

    def dispatch_structural_tag(self, key_string: str):
        return super().dispatch_structural_tag(key_string)

    def dispatch_json(self, key_string: str):
        try:
            validate_outlines_json_schema(json.loads(key_string))
            regex = build_regex_from_object(
                key_string,
                whitespace_pattern=self.whitespace_pattern,
            )
        except (
            NotImplementedError,
            json.decoder.JSONDecodeError,
            ValueError,
        ) as e:
            logger.error(f"Hit invalid json_schema: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
        return self._compile_regex(regex)

    def dispatch_regex(self, key_string: str):
        return self._compile_regex(key_string)


def build_regex_from_object(
    object: Union[str, BaseModel, Dict], whitespace_pattern: Optional[str] = None
):
    if isinstance(object, type(BaseModel)):
        schema = json.dumps(object.model_json_schema())
    elif isinstance(object, Dict):
        schema = json.dumps(object)
    else:
        schema = object
    return build_regex_from_schema(schema, whitespace_pattern)
