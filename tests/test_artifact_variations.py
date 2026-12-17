"""prompt.artifact_variations: a placeholder filled with one text drawn, by weight, from a
JSON artifact of the parent"""

import json
import random
from collections import Counter

import pytest

from openevolve.config import Config
from openevolve.prompt.sampler import PromptSampler

TARGETS = json.dumps(
    [
        {"weight": 3.0, "text": "Redesign `Stage {A}`."},
        {"weight": 1.0, "text": "Redesign `Product`."},
        {"weight": 0.0, "text": "Redesign `Free`."},
    ]
)


def sampler(template_dir) -> PromptSampler:
    (template_dir / "full_rewrite_user.txt").write_text("{artifacts}\n{rewrite_instruction}")
    config = Config()
    config.prompt.template_dir = str(template_dir)
    config.prompt.template_variations = {"rewrite_instruction": ["Do this: {target}"]}
    config.prompt.artifact_variations = {"target": "targets"}
    return PromptSampler(config.prompt)


def user_message(prompt_sampler: PromptSampler, artifacts: dict) -> str:
    return prompt_sampler.build_prompt(
        current_program="x = 1",
        program_metrics={"combined_score": 1.0},
        diff_based_evolution=False,
        template_key="full_rewrite_user",
        program_artifacts=artifacts,
    )["user"]


def test_texts_are_drawn_by_weight(tmp_path) -> None:
    prompt_sampler = sampler(tmp_path)
    random.seed(0)
    drawn = Counter(
        "Stage" if "Stage {A}" in message else "Product" if "Product" in message else "other"
        for message in (user_message(prompt_sampler, {"targets": TARGETS}) for _ in range(2000))
    )
    assert drawn["other"] == 0
    assert abs(drawn["Stage"] / 2000 - 0.75) < 0.03


def test_the_drawn_artifact_is_not_rendered(tmp_path) -> None:
    message = user_message(sampler(tmp_path), {"targets": TARGETS, "cost": "cost 12"})
    assert "cost 12" in message
    assert '"weight"' not in message


def test_a_parent_without_the_artifact_fails(tmp_path) -> None:
    with pytest.raises(ValueError, match="has no 'targets' artifact"):
        user_message(sampler(tmp_path), {"cost": "cost 12"})


def test_an_artifact_without_weight_fails(tmp_path) -> None:
    with pytest.raises(ValueError, match="no text with a positive weight"):
        user_message(sampler(tmp_path), {"targets": json.dumps([{"weight": 0, "text": "x"}])})
