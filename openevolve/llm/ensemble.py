"""
Model ensemble for LLMs
"""

import asyncio
import contextlib
import hashlib
import logging
import math
import random
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Dict, Iterator, List, Optional, Tuple, Type, TypeVar

from openevolve.config import LLMModelConfig
from openevolve.llm.agent_turn import AgentTurnLLM
from openevolve.llm.base import LLMInterface, UsageLimitError
from openevolve.llm.openai import OpenAILLM, ReplyT

logger = logging.getLogger(__name__)

_USAGE_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens")

ResultT = TypeVar("ResultT")


def add_usage(usage: Optional[Dict[str, Any]], extra: Any) -> Optional[Dict[str, Any]]:
    """`usage` with the token counts and the number of calls in `extra` added.

    `usage` counts as one call unless it has a `calls` count. An `extra` that is not a usage
    dict from at least one call leaves `usage` unchanged.
    """
    if not isinstance(extra, dict) or not extra.get("calls"):
        return usage
    merged = dict(usage or {})
    for key in _USAGE_COUNTS:
        merged[key] = (merged.get(key) or 0) + (extra.get(key) or 0)
    merged["calls"] = (merged.get("calls", 1) if usage else 0) + extra["calls"]
    return merged


def take_usage(llm: Any) -> Optional[Dict[str, Any]]:
    """`llm.take_usage()`, or None for an LLM that does not sum its usage"""
    take = getattr(llm, "take_usage", None)
    usage = take() if callable(take) else None
    return usage if isinstance(usage, dict) else None


_PROVIDER_REGISTRY = {
    "openai": lambda cfg: OpenAILLM(cfg),
}

try:
    from openevolve.llm.claude_code import ClaudeCodeLLM

    _PROVIDER_REGISTRY["claude_code"] = lambda cfg: ClaudeCodeLLM(cfg)
except ImportError:
    pass

try:
    from openevolve.llm.copilot_cli import CopilotCLILLM

    _PROVIDER_REGISTRY["copilot_cli"] = lambda cfg: CopilotCLILLM(cfg)
except ImportError:
    pass

try:
    from openevolve.llm.codex_app_server import CodexAppServerLLM

    _PROVIDER_REGISTRY["codex_app_server"] = lambda cfg: CodexAppServerLLM(cfg)
except ImportError:
    pass


def _create_model(model_cfg: LLMModelConfig) -> LLMInterface:
    if model_cfg.init_client:
        return model_cfg.init_client(model_cfg)
    provider = getattr(model_cfg, "provider", None)
    if provider and provider in _PROVIDER_REGISTRY:
        return _PROVIDER_REGISTRY[provider](model_cfg)
    return OpenAILLM(model_cfg)


# The kinds of iteration a model may be limited to (LLMModelConfig.iterations); None
# serves both
ITERATION_KINDS = (None, "diff", "full_rewrite")

# How an iteration picks its model among those that serve its kind (LLMConfig.model_selection)
MODEL_SELECTIONS = ("weighted", "round_robin")


class LLMEnsemble:
    """Ensemble of LLMs"""

    def __init__(self, models_cfg: List[LLMModelConfig]):
        self.models_cfg = models_cfg

        # Validate weights before initializing clients, which may have side effects.
        self.weights = [model.weight for model in models_cfg]
        if any(not math.isfinite(weight) or weight < 0 for weight in self.weights):
            raise ValueError("LLM ensemble weights must be finite and non-negative")
        total = sum(self.weights)
        if self.weights and total <= 0:
            raise ValueError("LLM ensemble must contain at least one model with a positive weight")
        if not math.isfinite(total):
            # Finite weights can still overflow when added. Rescale only this
            # case so ordinary normalization and seeded sampling stay unchanged.
            scale = max(self.weights)
            self.weights = [weight / scale for weight in self.weights]
            total = sum(self.weights)
        self.weights = [weight / total for weight in self.weights]
        for model in models_cfg:
            if model.iterations not in ITERATION_KINDS:
                raise ValueError(
                    f"{model.name}'s iterations is {model.iterations!r}, not one of "
                    f"{ITERATION_KINDS}"
                )

        # Validated before the clients too; the configs share it (LLMConfig.model_selection)
        self.model_selection = (
            models_cfg[0].model_selection if models_cfg else None
        ) or MODEL_SELECTIONS[0]
        if self.model_selection not in MODEL_SELECTIONS:
            raise ValueError(
                f"llm.model_selection is {self.model_selection!r}, not one of {MODEL_SELECTIONS}"
            )

        self.models = [_create_model(model_cfg) for model_cfg in models_cfg]

        # Set up random state for deterministic model selection
        self.random_state = random.Random()
        # Initialize with seed from first model's config if available
        if (
            models_cfg
            and hasattr(models_cfg[0], "random_seed")
            and models_cfg[0].random_seed is not None
        ):
            self.random_state.seed(models_cfg[0].random_seed)
            logger.debug(
                f"LLMEnsemble: Set random seed to {models_cfg[0].random_seed} for deterministic model selection"
            )

        # Only log if we have multiple models or this is the first ensemble
        if len(models_cfg) > 1 or not hasattr(logger, "_ensemble_logged"):
            logger.info(
                f"Initialized LLM ensemble with models: "
                + ", ".join(
                    f"{model.name} (weight: {weight:.2f})"
                    for model, weight in zip(models_cfg, self.weights)
                )
            )
            logger._ensemble_logged = True

        self.last_usage: Optional[Dict[str, Any]] = None
        # The program file the latest call's turn left (codex app-server's turn_program)
        self.last_turn_program: Optional[str] = None
        # Usage summed over every call since the last take_usage()
        self._usage: Optional[Dict[str, Any]] = None
        # Configured name of the model sampled for the latest request
        self.last_model: Optional[str] = None
        # The models that answered the latest call, when its model says (claude_code's
        # last_answered_by)
        self.last_answered_by: Optional[List[str]] = None
        # Set by reseed(); gives each iteration's requests their own seed
        self._iteration: Optional[int] = None
        # When each model that met its usage limit may be drawn again, by index: its reset,
        # within its usage_limit_min_wait and usage_limit_probe (UsageLimitError)
        self.limited_until: Dict[int, datetime] = {}
        # With round_robin selection, how many models each kind of request took that were
        # not given a turn (sample_index)
        self.turns: Dict[Optional[str], int] = {}
        # The open conversation's agent sessions, closed with it (conversation())
        self._conversation: Optional[contextlib.ExitStack] = None

    @contextlib.contextmanager
    def conversation(self) -> Iterator[None]:
        """Make the generate_with_context and generate_structured_with_context requests
        until exit one conversation per model: an agent turn model's first request opens
        its session (AgentTurnLLM.session), whose later requests continue the same agent
        session in the same directory, and every session opened closes at exit, on an
        exception too. Other models take each request's messages whole.

        Raises:
            RuntimeError: A conversation is already open
        """
        if self._conversation is not None:
            raise RuntimeError("A conversation is already open")
        with contextlib.ExitStack() as stack:
            self._conversation = stack
            try:
                yield
            finally:
                self._conversation = None

    def _conversing(self, index: int) -> LLMInterface:
        """The model at `index`, in a session of the open conversation if it is an agent
        turn model"""
        model = self.models[index]
        if (
            self._conversation is not None
            and isinstance(model, AgentTurnLLM)
            and model.active_session is None
        ):
            self._conversation.enter_context(model.session())
        return model

    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using a randomly selected model based on weights"""
        index = self.sample_index()
        model = self.models[index]
        res = await self._serve(
            index, model.generate(prompt, **self._request_kwargs(index, kwargs))
        )
        self._record_usage(model)
        return res

    async def generate_with_context(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        model_index: Optional[int] = None,
        **kwargs,
    ) -> str:
        """Generate text using a system message and conversational context, with the model
        at `model_index` (from sample_index()) or, when None, one sampled now"""
        index = self.sample_index() if model_index is None else model_index
        model = self._conversing(index)
        res = await self._serve(
            index,
            model.generate_with_context(
                system_message, messages, **self._request_kwargs(index, kwargs)
            ),
        )
        self._record_usage(model)
        return res

    async def generate_structured_with_context(
        self,
        system_message: str,
        messages: List[Dict[str, str]],
        output_type: Type[ReplyT],
        model_index: Optional[int] = None,
        **kwargs,
    ) -> ReplyT:
        """generate_with_context, returning the reply parsed into `output_type` by the
        model's structured output (llm.structured_output)"""
        index = self.sample_index() if model_index is None else model_index
        model = self._conversing(index)
        res = await self._serve(
            index,
            model.generate_structured_with_context(
                system_message, messages, output_type, **self._request_kwargs(index, kwargs)
            ),
        )
        self._record_usage(model)
        return res

    async def _serve(self, index: int, request: Awaitable[ResultT]) -> ResultT:
        """`request`'s result; on the usage limit of the model at `index`, keep when it
        may be drawn again (limited_until), and raise"""
        try:
            return await request
        except UsageLimitError as error:
            config = self.models_cfg[index]
            now = datetime.now(timezone.utc)
            earliest = now + timedelta(seconds=config.usage_limit_min_wait)
            probe = now + timedelta(seconds=config.usage_limit_probe)
            reset = probe if error.resets_at is None else error.resets_at
            self.limited_until[index] = min(max(reset, earliest), probe)
            logger.warning(
                f"{config.name} is at its usage limit (reset "
                f"{'unnamed' if error.resets_at is None else error.resets_at.isoformat()}): "
                f"not drawn until {self.limited_until[index].isoformat()}, when one request "
                f"probes it ({error})"
            )
            raise

    def _free(self, iteration: Optional[str]) -> List[float]:
        """Each model's weight if it serves `iteration` (any kind when None) and is not at
        its usage limit now, else 0"""
        now = datetime.now(timezone.utc)
        return [
            (
                weight
                if (iteration is None or model.iterations in (None, iteration))
                and self.limited_until.get(index, now) <= now
                else 0.0
            )
            for index, (model, weight) in enumerate(zip(self.models_cfg, self.weights))
        ]

    def wait_for(self, kinds: List[str]) -> str:
        """The first of `kinds` a model not at its usage limit serves; while none does,
        block until the next model of those kinds may be drawn again. The first kind is
        the one asked for, the rest its substitutes while its models are at their limit

        Raises:
            ValueError: No model with a positive weight serves `kinds[0]`
        """
        serving = {
            index
            for index, (model, weight) in enumerate(zip(self.models_cfg, self.weights))
            if weight > 0 and any(model.iterations in (None, kind) for kind in kinds)
        }
        if not any(
            weight > 0 and model.iterations in (None, kinds[0])
            for model, weight in zip(self.models_cfg, self.weights)
        ):
            raise ValueError(f"No model with a positive weight serves {kinds[0]} iterations")
        while True:
            for kind in kinds:
                if sum(self._free(kind)) > 0:
                    return kind
            until = min(self.limited_until[index] for index in serving)
            logger.warning(
                f"Every model that serves {' or '.join(kinds)} iterations is at its usage "
                f"limit: the iteration waits until {until.isoformat()}"
            )
            time.sleep(max(0.0, (until - datetime.now(timezone.utc)).total_seconds()))

    def _record_usage(self, model: LLMInterface) -> None:
        """Keep the usage `model` reported for the call it just answered, the program
        file its turn left (turn_program) and the models that answered it"""
        self.last_usage = getattr(model, "last_usage", None)
        self.last_turn_program = getattr(model, "last_turn_program", None)
        self.last_answered_by = getattr(model, "last_answered_by", None)
        if isinstance(self.last_usage, dict):
            self._usage = add_usage(self._usage, dict(self.last_usage, calls=1))

    def take_usage(self) -> Optional[Dict[str, Any]]:
        """Token counts and number of calls summed since the last take, or None; restarts the sum"""
        usage, self._usage = self._usage, None
        return usage

    def reseed(self, iteration: int) -> None:
        """Seed model sampling from the configured seed and `iteration`, so the pick depends
        on the iteration rather than on how many picks this worker process has already made"""
        seed = getattr(self.models_cfg[0], "random_seed", None) if self.models_cfg else None
        if seed is not None:
            self.random_state.seed(f"{seed}:{iteration}")
        self._iteration = iteration

    def _request_kwargs(self, index: int, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """After reseed(iteration), send a seed derived from the model's seed and the
        iteration. A fixed seed would make every identical prompt (common early on, when
        iterations share a parent) return the identical response on providers that honour it"""
        if self._iteration is None or "seed" in kwargs:
            return kwargs
        seed = getattr(self.models_cfg[index], "random_seed", None)
        if seed is None:
            return kwargs
        digest = hashlib.sha256(f"{seed}:{self._iteration}:request".encode()).digest()
        return {**kwargs, "seed": int.from_bytes(digest[:4], "big") & 0x7FFFFFFF}

    def sample_index(self, iteration: Optional[str] = None, turn: Optional[int] = None) -> int:
        """Index of a model sampled from the ensemble based on weights, or with round_robin
        selection the model whose turn it is among those with a positive weight that serve
        this kind, in the order of the configs: the `turn`-th, counted round, or without a
        turn the one after the model this process's last such request took; given the kind
        of `iteration` ("diff" or "full_rewrite"), among the models that serve it and are not
        at their usage limit (limited_until; wait_for() waits for one), so a limited model's
        turn goes to the next

        Raises:
            ValueError: No model with a positive weight serves `iteration`, or every one
                is at its usage limit
        """
        weights = self._free(iteration)
        if sum(weights) <= 0:
            raise ValueError(f"No model with a positive weight serves {iteration} iterations now")
        if self.model_selection == "round_robin":
            if turn is None:
                turn = self.turns.get(iteration, 0)
                self.turns[iteration] = turn + 1
            serving = [
                index
                for index, (model, weight) in enumerate(zip(self.models_cfg, self.weights))
                if weight > 0 and (iteration is None or model.iterations in (None, iteration))
            ]
            index = next(
                serving[(turn + step) % len(serving)]
                for step in range(len(serving))
                if weights[serving[(turn + step) % len(serving)]] > 0
            )
        else:
            index = self.random_state.choices(range(len(self.models)), weights=weights, k=1)[0]
        self.last_model = self.models_cfg[index].name
        logger.info(f"Sampled model: {self.last_model}")
        return index

    def _sample_model(self) -> LLMInterface:
        """Sample a model from the ensemble based on weights"""
        return self.models[self.sample_index()]

    async def generate_multiple(self, prompt: str, n: int, **kwargs) -> List[str]:
        """Generate multiple texts in parallel"""
        tasks = [self.generate(prompt, **kwargs) for _ in range(n)]
        return await asyncio.gather(*tasks)

    async def parallel_generate(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate responses for multiple prompts in parallel"""
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)

    async def generate_all_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> List[Optional[str]]:
        """Request feedback from positive-weight models.

        Keep a None slot for each disabled model so response indices still match
        the ensemble weights when the evaluator aggregates and logs feedback.
        """
        responses: List[Optional[str]] = []
        for model, weight in zip(self.models, self.weights):
            if weight <= 0:
                responses.append(None)
                continue
            responses.append(await model.generate_with_context(system_message, messages, **kwargs))
            self._record_usage(model)
        return responses
