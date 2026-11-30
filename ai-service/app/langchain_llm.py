"""
LangChain Chat Model adapter module.

Integrates ChatOllama with the local Llama 3.2 3B model while maintaining
fallback to the custom Ollama integration in app.llm.
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app import config
from app.config import DEFAULT_SYSTEM_PROMPT, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from app.llm import generate_response as custom_generate_response
from app.schemas import Message, Role

logger = logging.getLogger(__name__)


def get_chat_model(
    model: str | None = None,
    temperature: float = 0.7,
    timeout: float | None = None,
) -> ChatOllama:
    """
    Construct a ChatOllama instance connected to the local Ollama instance.
    """
    target_model = model or OLLAMA_MODEL
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=target_model,
        temperature=temperature,
        timeout=timeout or OLLAMA_TIMEOUT,
    )


def _convert_to_langchain_messages(
    user_message: str,
    conversation_history: list[Message] | None = None,
    system_prompt: str | None = None,
) -> list[SystemMessage | HumanMessage | AIMessage]:
    """Convert Nexus AI Message objects into LangChain message objects."""
    prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    lc_messages: list[SystemMessage | HumanMessage | AIMessage] = [SystemMessage(content=prompt)]

    if conversation_history:
        for msg in conversation_history:
            role_val = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
            if role_val == "user":
                lc_messages.append(HumanMessage(content=msg.content))
            elif role_val == "assistant":
                lc_messages.append(AIMessage(content=msg.content))
            elif role_val == "system":
                lc_messages.append(SystemMessage(content=msg.content))

    lc_messages.append(HumanMessage(content=user_message))
    return lc_messages


async def langchain_generate_response(
    user_message: str,
    conversation_history: list[Message] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    temperature: float = 0.7,
    fallback_to_custom: bool = True,
) -> tuple[str, str]:
    """
    Generate a complete LLM response using LangChain ChatOllama.

    Falls back to custom generate_response if LangChain raises an exception.
    """
    target_model = model or (config.LLM_MODEL if config.LLM_PROVIDER != "ollama" else OLLAMA_MODEL)
    if config.LLM_PROVIDER != "ollama":
        return await custom_generate_response(
            user_message=user_message,
            conversation_history=conversation_history,
            system_prompt=system_prompt,
            model=target_model,
        )
    try:
        chat_llm = get_chat_model(model=target_model, temperature=temperature)
        lc_messages = _convert_to_langchain_messages(
            user_message=user_message,
            conversation_history=conversation_history,
            system_prompt=system_prompt,
        )
        response = await chat_llm.ainvoke(lc_messages)
        content = response.content if isinstance(response.content, str) else str(response.content)
        return content, target_model

    except Exception as exc:
        if fallback_to_custom:
            logger.warning("LangChain generation failed: %s; falling back to custom LLM module", exc)
            return await custom_generate_response(
                user_message=user_message,
                conversation_history=conversation_history,
                system_prompt=system_prompt,
                model=target_model,
            )
        raise RuntimeError(f"LangChain generation error: {exc}") from exc


async def langchain_generate_response_stream(
    user_message: str,
    conversation_history: list[Message] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    temperature: float = 0.7,
) -> AsyncIterator[str]:
    """
    Stream tokens from ChatOllama token by token.
    """
    target_model = model or OLLAMA_MODEL
    chat_llm = get_chat_model(model=target_model, temperature=temperature)
    lc_messages = _convert_to_langchain_messages(
        user_message=user_message,
        conversation_history=conversation_history,
        system_prompt=system_prompt,
    )
    async for chunk in chat_llm.astream(lc_messages):
        if chunk.content:
            text = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
            yield text
