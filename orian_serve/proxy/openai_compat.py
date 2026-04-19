"""
openai_compat.py — OpenAI-compatible request/response schemas.

Defines Pydantic models matching the /v1/chat/completions API so any
OpenAI client can use Orian Serve as a drop-in proxy with no code changes.
"""

import time
import uuid
from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "gpt2"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=100, ge=1, le=4096)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    stream: bool = False
    priority: int = Field(default=0, ge=0, le=1)


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "gpt2"
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage


def build_response(
    prompt: str,
    response_text: str,
    model: str = "gpt2",
) -> ChatCompletionResponse:
    """
    Wrap a plain text response into an OpenAI-compatible response object.

    Args:
        prompt:        The original prompt string
        response_text: Generated text
        model:         Model name label

    Returns:
        ChatCompletionResponse
    """
    prompt_tokens = max(1, len(prompt.split()))
    completion_tokens = max(1, len(response_text.split()))

    return ChatCompletionResponse(
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=response_text),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
