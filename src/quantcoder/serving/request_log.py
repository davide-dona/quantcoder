import hashlib
import json
import os
import time
from collections.abc import Awaitable, Callable, MutableMapping
from pathlib import Path
from typing import Any, Self

import pandas as pd

from quantcoder.parquet import ParquetTable

_PATH_ENV = 'QUANTCODER_REQUEST_LOG'


class RequestLog(ParquetTable):
    """The chat completions one server answered, one row per request.

    The server writes it as JSONL rather than Parquet: `RequestLogMiddleware` appends a
    line per request from inside the vLLM process, which is stopped with SIGTERM, so every
    line written before that stays readable.
    """

    FILE_NAME = 'requests.jsonl'
    COLUMNS = {
        'response_id': 'string',
        'prompt_key': 'string',  # `prompt_key` of the request's messages, which names the task
        'start_time': 'float64',  # Unix time the request arrived
        'latency_s': 'float64',  # from the request's arrival to the last byte of the response
        'status': 'int64',
        'prompt_tokens': 'Int64',
        'completion_tokens': 'Int64',
        'num_choices': 'Int64',
        'finish_reason': 'string',  # of the first choice
        'num_tool_calls': 'Int64',  # in the first choice
    }

    @classmethod
    def from_jsonl(cls, path: Path) -> Self:
        """Read the log a server wrote.

        Args:
            path: The JSONL file of `RequestLogMiddleware`.

        Returns:
            Self: The log.
        """
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        return cls(pd.DataFrame(rows, columns=list(cls.COLUMNS)))


class RequestLogMiddleware:
    """ASGI middleware that appends a `RequestLog` row for every chat completion to a JSONL file.

    vLLM loads it with `--middleware quantcoder.serving.request_log.RequestLogMiddleware` and builds it
    with the app as its only argument, so the file is named by an environment variable, which
    `environment` sets. Only non-streaming responses carry their usage in the body.
    """

    @staticmethod
    def environment(path: Path) -> dict[str, str]:
        """Return the environment variables that make a server started with them log to `path`.

        Args:
            path: The JSONL file the middleware appends to.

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
        self.path = Path(os.environ[_PATH_ENV])

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        """Pass the request through and log it with its response.

        Args:
            scope: The ASGI connection scope.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        if scope['type'] != 'http' or scope['path'] != '/v1/chat/completions':
            await self.app(scope, receive, send)
            return
        start_time = time.time()
        start = time.perf_counter()
        status = 0
        request_body = bytearray()
        body = bytearray()

        async def receive_and_record() -> MutableMapping[str, Any]:
            message = await receive()
            if message['type'] == 'http.request':
                request_body.extend(message.get('body', b''))
            return message

        async def send_and_record(message: MutableMapping[str, Any]) -> None:
            nonlocal status
            if message['type'] == 'http.response.start':
                status = message['status']
            elif message['type'] == 'http.response.body':
                body.extend(message.get('body', b''))
            await send(message)

        await self.app(scope, receive_and_record, send_and_record)
        row = _response_row(bytes(body), start_time=start_time, latency_s=time.perf_counter() - start, status=status)
        try:
            row['prompt_key'] = prompt_key(json.loads(request_body)['messages'])
        except (ValueError, KeyError):
            pass
        with self.path.open('a') as file:
            file.write(json.dumps(row) + '\n')


def prompt_key(messages: list[dict[str, Any]]) -> str | None:
    """Return a short hash of the first user message of a conversation.

    An agent sends the task in its first user message and resends it with every request,
    so the hash ties each request to its task. Content split into parts is joined first,
    since clients may send the same text either way.

    Args:
        messages: The conversation, as chat completion messages.

    Returns:
        str | None: The hash, or None when no message is from the user.
    """
    for message in messages:
        if message.get('role') != 'user':
            continue
        content = message.get('content')
        if isinstance(content, list):
            content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
        return hashlib.sha256(str(content).encode()).hexdigest()[:16]
    return None


def _response_row(body: bytes, *, start_time: float, latency_s: float, status: int) -> dict[str, Any]:
    """Build the log row of one response from its body."""
    row: dict[str, Any] = dict.fromkeys(RequestLog.COLUMNS)
    row.update(start_time=start_time, latency_s=latency_s, status=status)
    try:
        response = json.loads(body)
    except ValueError:
        return row
    usage = response.get('usage') or {}
    choices = response.get('choices') or []
    row.update(
        response_id=response.get('id'),
        prompt_tokens=usage.get('prompt_tokens'),
        completion_tokens=usage.get('completion_tokens'),
        num_choices=len(choices),
    )
    if choices:
        row.update(
            finish_reason=choices[0].get('finish_reason'),
            num_tool_calls=len(choices[0].get('message', {}).get('tool_calls') or []),
        )
    return row
