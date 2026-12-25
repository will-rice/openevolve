"""
Reply types for llm.structured_output

With structured output on, an iteration asks the model for one of these objects through the
OpenAI SDK's structured outputs instead of text: edits for a diff-based iteration instead of
SEARCH/REPLACE blocks, the whole program for a full rewrite instead of a code block. The field
descriptions are part of the JSON schema the model sees, so they carry the instructions.
"""

from typing import List

from pydantic import BaseModel, ConfigDict, Field


class CodeEdit(BaseModel):
    """One targeted edit to the current program"""

    # Strict structured outputs require additionalProperties: false on every object
    model_config = ConfigDict(extra="forbid")

    search: str = Field(
        description=(
            "Exact lines copied from the current program, including indentation, that occur "
            "exactly once in it. These lines are replaced."
        )
    )
    replace: str = Field(description="The lines that replace `search`.")


class EditReply(BaseModel):
    """A diff-based reply: targeted edits to the current program"""

    model_config = ConfigDict(extra="forbid")

    explanation: str = Field(description="Your reasoning and what the edits change.")
    edits: List[CodeEdit] = Field(
        min_length=1,
        description=(
            "Targeted edits to the current program, applied in order. Do not rewrite the "
            "entire program."
        ),
    )


class EditReplyWithChangesDescription(EditReply):
    """A diff-based reply that also updates the program's Changes Description"""

    changes_description: str = Field(
        description=(
            "The whole updated Changes Description: the previous one revised to include this "
            "change, not only the new part. Must not be empty. Describe only what your edits "
            "change; if they finish or correct a change an item already claims, rewrite that "
            "item to say what the code now does."
        )
    )


class RewriteReply(BaseModel):
    """A full-rewrite reply: the whole new program"""

    model_config = ConfigDict(extra="forbid")

    explanation: str = Field(description="Your reasoning and what the rewrite changes.")
    code: str = Field(
        description=(
            "The complete rewritten program, from its first line to its last, as it will be "
            "run. Not a diff, not an excerpt, and not wrapped in a code fence."
        )
    )


class RewriteReplyWithChangesDescription(RewriteReply):
    """A full-rewrite reply that also updates the program's Changes Description"""

    changes_description: str = Field(
        description=(
            "The whole updated Changes Description: the previous one revised to include this "
            "rewrite, not only the new part. Must not be empty. Describe what the rewritten "
            "program does differently; drop or rewrite items that no longer hold."
        )
    )


class FileRewriteReply(BaseModel):
    """A full-rewrite or diff reply whose program is the turn's program file as the model
    left it (codex app-server's turn_program), not the reply's text or edits: a program of
    hundreds of thousands of characters is too long for a reply, and edits applied after
    the turn are a program the turn did not test"""

    model_config = ConfigDict(extra="forbid")

    explanation: str = Field(description="Your reasoning and what your change to the program does.")


class FileRewriteReplyWithChangesDescription(FileRewriteReply):
    """A FileRewriteReply that also updates the program's Changes Description"""

    changes_description: str = Field(
        description=(
            "The whole updated Changes Description: the previous one revised to include this "
            "change, not only the new part. Must not be empty. Describe what the changed "
            "program does differently; drop or rewrite items that no longer hold."
        )
    )
