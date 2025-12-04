# app.py
# A Chainlit app that connects to an OpenAI-compatible server (custom base_url),
# fetches available models, lets the user pick one, asks for an API key,
# provides a max_tokens option, and runs a chat with memory.
#
# Run:
#   pip install chainlit openai httpx
#   chainlit run app.py -w
#
# Notes:
# - Works with servers that implement OpenAI-compatible endpoints:
#   - /models
#   - /chat/completions (preferred for chat)
#   - /completions (fallback if chat is not available)
# - The base_url should point to your server's API root (e.g., https://host/v1).
#   If your server does not use /v1, just use the proper root.

import asyncio
from typing import List, Dict, Any, Optional

import chainlit as cl
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

import base64



def _normalize_base_url(url: str) -> str:
    # Strip trailing slashes to avoid double slashes
    return url.strip().rstrip("/")


async def _list_models(client: AsyncOpenAI) -> List[str]:
    res = await client.models.list()
    # Prefer model.id sorting for a stable list
    model_ids = sorted([m.id for m in res.data])
    # Optional: filter out known non-text models if needed
    return model_ids


def _format_chat_to_prompt(messages: List[ChatCompletionMessageParam]) -> str:
    # Basic conversion of chat history into a plain prompt for /completions fallback
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            lines.append(f"System: {content}")
        elif role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        else:
            lines.append(f"{role.capitalize()}: {content}")
    lines.append("Assistant:")  # Encourage the model to continue from assistant role
    return "\n".join(lines)


async def _chat_completion(
    client: AsyncOpenAI,
    model: str,
    messages: List[ChatCompletionMessageParam],
    max_tokens: int,
    stream_to: Optional[cl.Message] = None,
) -> str:
    """
    Try /chat/completions first; if it fails (e.g., endpoint not supported),
    fallback to /completions using a flattened prompt.
    """
    # First, try chat.completions
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            stream=True,
        )
        collected = []
        async for event in stream:
            # Each event contains deltas for the response
            delta = event.choices[0].delta if event.choices else None
            if delta and (content := (delta.content or "")):
                collected.append(content)
                if stream_to:
                    await stream_to.stream_token(content)
        return "".join(collected).strip()
    except Exception:
        # Fallback: try /completions with a composed prompt
        prompt = _format_chat_to_prompt(messages)
        try:
            stream = await client.completions.create(
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                stream=True,
            )
            collected = []
            async for event in stream:
                text = ""
                if hasattr(event, "choices") and event.choices:
                    # event.choices[0].text exists for /completions stream deltas
                    text = getattr(event.choices[0], "text", "") or ""
                if text:
                    collected.append(text)
                    if stream_to:
                        await stream_to.stream_token(text)
            return "".join(collected).strip()
        except Exception as e:
            raise RuntimeError(
                "Both /chat/completions and /completions failed on the target server."
            ) from e


async def _ask_text(prompt: str, placeholder: Optional[str] = None) -> str:
    msg = cl.AskUserMessage(
        content=prompt if not placeholder else f"{prompt}\n\n{placeholder}",
        timeout=None,
        raise_on_timeout=False,
    )
    ans = await msg.send()
    if not ans or "content" not in ans or not ans["content"].strip():
        raise ValueError("No input received.")
    return ans["content"].strip()


async def _ask_choice(prompt: str, choices: List[str]) -> str:
    # For long model lists, we can chunk into multiple action messages.
    # Here we offer up to 20 actions per message for usability.
    if not choices:
        raise ValueError("No choices available.")

    if len(choices) <= 20:
        actions = [cl.Action(name="choose_model", value=ch, label=ch) for ch in choices]
        msg = cl.AskActionMessage(content=prompt, actions=actions, timeout=None)
        res = await msg.send()
        if not res or "value" not in res or not res["value"]:
            raise ValueError("No selection received.")
        return res["value"]

    # Paginate if many models
    page_size = 20
    page = 0
    while True:
        start = page * page_size
        end = min(len(choices), start + page_size)
        page_choices = choices[start:end]
        actions = [cl.Action(name="choose_model", value=ch, label=ch) for ch in page_choices]

        nav_actions = []
        if start > 0:
            nav_actions.append(cl.Action(name="nav_prev", value="prev", label="<< Prev"))
        if end < len(choices):
            nav_actions.append(cl.Action(name="nav_next", value="next", label="Next >>"))

        msg = cl.AskActionMessage(
            content=f"{prompt}\n\nShowing {start+1}-{end} of {len(choices)}",
            actions=actions + nav_actions,
            timeout=None,
        )
        res = await msg.send()
        if not res or "value" not in res or not res["value"]:
            raise ValueError("No selection received.")
        if res["value"] == "prev":
            page = max(page - 1, 0)
            continue
        if res["value"] == "next":
            if end < len(choices):
                page += 1
            continue
        return res["value"]


def _parse_max_tokens(s: str, default: int = 512, min_val: int = 1, max_val: int = 32768) -> int:
    try:
        val = int(s.strip())
        return max(min_val, min(val, max_val))
    except Exception:
        return default


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(
        content=(
            "Welcome! This app connects to an OpenAI-compatible API.\n"
        )
    ).send()

    # Ask for base URL and API key
    base_url = "https://chat-ai.academiccloud.de/v1"
    base_url = _normalize_base_url(base_url)

    api_key = "INSERT_KEY_HERE"

    # Create client and list models
    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    

    try:
        models = await _list_models(client)
        await cl.Message(
            content='List of models, choose one with /models:\n '.join(map(str, models))
        ).send()
    except Exception as e:
        await cl.Message(
            content=f"Failed to list models from {base_url}. Error: {e}"
        ).send()
        return
        
    if not models:
        await cl.Message(
            content="No models were returned by the server. Please check your server configuration."
        ).send()
        return

    #chosen_model = await _ask_choice("Select a model:", models)
    chosen_model = "medgemma-27b-it"

    #max_tokens_str = await _ask_text(
    #    "Enter max tokens for responses (e.g., 512):", placeholder="Default: 512"
    #)
    #max_tokens = _parse_max_tokens(max_tokens_str, default=512)
    max_tokens = 16384

    # Save session state
    cl.user_session.set("client", client)
    cl.user_session.set("model", chosen_model)
    cl.user_session.set("max_tokens", max_tokens)

    # Initialize message history (memory)
    system_prompt = "You are a helpful AI assistant."
    history: List[ChatCompletionMessageParam] = [{"role": "system", "content": system_prompt}]
    cl.user_session.set("history", history)

    await cl.Message(
        content=(
            f"Setup complete.\n"
            f"- Model: {chosen_model}, change with /model\n"
            f"- Max tokens: {max_tokens}, change with maxtokens\n\n"
            "You can start chatting now!"
        )
    ).send()

def _encode_image_to_data_url(path: str, mime: Optional[str] = None) -> str:
    if not mime:
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"

@cl.on_message
async def on_message(message: cl.Message):
    # Retrieve session items
    client: Optional[AsyncOpenAI] = cl.user_session.get("client")
    model: Optional[str] = cl.user_session.get("model")
    max_tokens: Optional[int] = cl.user_session.get("max_tokens")
    history: Optional[List[Dict[str, Any]]] = cl.user_session.get("history")

    if not client or not model or not history or not max_tokens:
        await cl.Message(
            content="The session is not initialized. Please restart the chat to set up the connection."
        ).send()
        return

    # Support simple commands to update settings mid-chat
    content = message.content.strip()
    
    with open('history.txt','a') as f:
        f.write(content + "\n")
        f.close()
    
    if content.lower().startswith("/model "):
        new_model = content.split(" ", 1)[1].strip()
        cl.user_session.set("model", new_model)
        await cl.Message(content=f"Model updated to: {new_model}").send()
        return
    if content.lower().startswith("/maxtokens "):
        new_max = _parse_max_tokens(content.split(" ", 1)[1].strip(), default=max_tokens)
        cl.user_session.set("max_tokens", new_max)
        await cl.Message(content=f"Max tokens updated to: {new_max}").send()
        return
        
    #show images in the ui
    images = [file for file in message.elements if "image" in file.mime]
    if images:
        image_path = images[0].path
        assistant_image = cl.Image(path=image_path, name="user_image", display="inline")
        await cl.Message(
            content=f"Received {len(images)} image(s)", elements=[assistant_image]
        ).send()        
    
    # Build multimodal user content
    if images:
        # Create content parts: optional text + image parts
        content_parts: List[Dict[str, Any]] = []
        if content:
            content_parts.append({"type": "text", "text": content})

        for img in images:
            data_url = _encode_image_to_data_url(img.path, getattr(img, "mime", None))
            content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
        user_content: Any = content_parts
    else:
        user_content = content    
    

    # Append user message to history (memory)
    history.append({"role": "user", "content": user_content})

    # Prepare a message for streaming the assistant's reply
    reply_msg = cl.Message(content="")
    await reply_msg.send()

    try:
        answer = await _chat_completion(
            client=client,
            model=model,
            messages=history,
            max_tokens=max_tokens,
            stream_to=reply_msg,
        )
    except Exception as e:
        await reply_msg.update(content=f"Error during completion: {e}")
        return

    # Append assistant response to memory
    history.append({"role": "assistant", "content": answer})
    cl.user_session.set("history", history)

    # Finalize the streamed message (no-op content update to mark completion)
    await reply_msg.update()

    with open('history.txt','a') as f:
        f.write(reply_msg.content + "\n")
        f.close()
