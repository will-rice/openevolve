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
    `resets_at`. The ensemble sends that model's requests to another model of the same
    kind until then, or holds them for the reset when none serves it (LLMEnsemble)

    Attributes:
        resets_at: When the limit resets (timezone-aware)
    """

    def __init__(self, message: str, resets_at: datetime):
        super().__init__(message)
        self.resets_at = resets_at


class ProviderOutage(RuntimeError):
    """A model cannot serve any request until a person acts, such as logging in: the run
    stops, since every iteration would fail the same way"""
