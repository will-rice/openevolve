"""
Base LLM interface
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces"""

    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from a prompt"""
        pass

    @abstractmethod
    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context"""
        pass


class UsageLimitError(RuntimeError):
    """A model's account is at its usage limit: no request it serves can succeed before
    `resets_at`. The ensemble draws other models until then (LLMEnsemble)

    Attributes:
        resets_at: When the provider says the limit resets (timezone-aware), or None
            when it names no reset
    """

    def __init__(self, message: str, resets_at: Optional[datetime]):
        # Both in args, so the error pickles back whole
        super().__init__(message, resets_at)
        self.resets_at = resets_at

    def __str__(self) -> str:
        return self.args[0]


class ProviderOutage(RuntimeError):
    """A model cannot serve any request until a person acts, such as logging in: the run
    stops, since every iteration would fail the same way"""
