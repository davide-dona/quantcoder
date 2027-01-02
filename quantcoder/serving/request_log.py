import contextlib
import hashlib
import json
import os
import pathlib
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from quantcoder import tables

_PATH_ENV = "QUANTCODER_REQUEST_LOG"


class Requests(tables.Table):
    """Every request the server has served, one row per request."""

    FILE_NAME = "requests.jsonl"
    COLUMNS = {
        "prompt_key": "string",  # `prompt_key` of the request's messages, shared by one conversation
        "start_time": "float64",  # Unix time the request arrived
        "latency_s": "float64",  # from the request's arrival to the last byte of the response
        "prompt_tokens": "Int64",
        "completion_tokens": "Int64",
    }


class RequestLogMiddleware:
    """ASGI middleware that logs every request.

    The path to the log file is read from the environment variable `QUANTCODER_REQUEST_LOG`.
    """

    @staticmethod
    def environment(path: pathlib.Path) -> dict[str, str]:
        """Return the environment variables to set for the server to log requests.

        Args:
            path: The JSONL file to append to.

        Returns:
            dict[str, str]: The variables to add to the server's environment.
        """
        return {_PATH_ENV: str(path.resolve())}

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        """Wrap the server's app.

        Args:
            app: The ASGI app the middleware wraps.
        """
        self.app = app
        # Retrieve the path from the environment variable,
        # previously set by `RequestLogMiddleware.environment`.
        self.path = pathlib.Path(os.environ[_PATH_ENV])

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        """Pass the request through and log it.

        Args:
            scope: The ASGI connection scope.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        # Ignore non-HTTP requests and non-chat-completion requests
        if scope["type"] != "http" or scope["path"] != "/v1/chat/completions":
            await self.app(scope, receive, send)
            return

        start_time = time.time()
        start = time.perf_counter()
        request_body = bytearray()
        response_body = bytearray()

        async def receive_and_record() -> MutableMapping[str, Any]:
            """Receive the request body and record it."""
            message = await receive()
            if message["type"] == "http.request":
                request_body.extend(message.get("body", b""))
            return message

        async def send_and_record(message: MutableMapping[str, Any]) -> None:
            """Send the response and record it."""
            if message["type"] == "http.response.body":
                response_body.extend(message.get("body", b""))
            await send(message)

        # Await the request and response, recording them along the way.
        await self.app(scope, receive_and_record, send_and_record)
        # Write the log row after the response is sent, so we can record the latency.
        row = {"start_time": start_time, "latency_s": time.perf_counter() - start}
        with contextlib.suppress(ValueError, KeyError):
            row["prompt_key"] = prompt_key(json.loads(request_body)["messages"])
        # A failed request has no usage, so its tokens stay null.
        with contextlib.suppress(ValueError, KeyError, TypeError):
            usage = json.loads(response_body)["usage"]
            row["prompt_tokens"] = usage["prompt_tokens"]
            row["completion_tokens"] = usage["completion_tokens"]
        with self.path.open("a") as file:
            file.write(json.dumps(row) + "\n")


def prompt_key(messages: list[dict[str, Any]]) -> str | None:
    """Return a short hash of the first user message, which groups the requests of one conversation.

    Args:
        messages: The conversation, as chat completion messages.

    Returns:
        str | None: The hash, or None when no message is from the user.
    """
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        # Keep the first 16 hex digits of the SHA256 hash of the content,
        # enough to avoid collisions
        return hashlib.sha256(str(content).encode()).hexdigest()[:16]
    return None
