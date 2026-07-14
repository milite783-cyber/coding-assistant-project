from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.settings import ModelSettings


# 1. Implement the ReasoningEffort capability.
#    Override the get_model_settings() method.
class ReasoningEffort(AbstractCapability[Any]):
    def get_model_settings(self) -> Callable[[RunContext[Any]], ModelSettings]:
        def _set_reasoning_effort(ctx: RunContext[Any]) -> ModelSettings:
            prompt = ctx.prompt or ""
            word_count = len(prompt.split())

            if word_count < 10:
                effort = "low"
            elif word_count < 30:
                effort = "medium"
            else:
                effort = "high"

            return ModelSettings(openai_reasoning_effort=effort)

        return _set_reasoning_effort