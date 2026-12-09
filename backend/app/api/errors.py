"""Consistent error responses that never leak internals."""

from __future__ import annotations

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("app.api")


class ErrorResponse(BaseModel):
    """Readable API error detail."""

    detail: str


# Return a 422 that lists only the field locations and messages.
async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    # Echoing submitted values back (FastAPI's default) could repeat
    # passwords or financial details into logs and proxies; send only
    # where and why validation failed.
    assert isinstance(exc, RequestValidationError)
    errors = [
        {
            "loc": list(error.get("loc", ())),
            "msg": error.get("msg", ""),
            "type": error.get("type", ""),
        }
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


# Log an unexpected crash and return a generic 500 with a reference ID.
async def _unhandled_error(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled error (request %s)", request_id)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Something went wrong on our side. Reference: {request_id}."},
    )


# Register the validation and catch-all error handlers on the app.
def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unhandled_error)


class RequestGuardMiddleware:
    """Assign request IDs, add security headers and cap request body size.

    Implemented as plain ASGI so it doesn't buffer streaming responses.
    """

    # Store the wrapped app and the maximum request body size.
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    # Tag each HTTP request with an ID, enforce the body size limit, and add security headers.
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # A short ID is enough for support lookups and keeps headers small.
        request_id = uuid.uuid4().hex[:16]
        scope.setdefault("state", {})["request_id"] = request_id
        headers = dict(scope.get("headers") or [])
        # Fast path: reject on the declared size before reading any body.
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_large = int(declared) > self.max_body_bytes
            except ValueError:
                too_large = True
            if too_large:
                await self._reject(send, request_id)
                return

        received = 0
        exceeded = False
        started = False

        # Count request body bytes as they arrive and cut off oversized bodies.
        async def limited_receive() -> Message:
            # A chunked body with no Content-Length is counted as it arrives.
            # Once over the limit the app sees a disconnect, and whatever it
            # tries to send is replaced with a 413 below.
            nonlocal received, exceeded
            if exceeded:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    exceeded = True
                    return {"type": "http.disconnect"}
            return message

        # Add the request ID and security headers to each response.
        async def send_with_headers(message: Message) -> None:
            nonlocal started
            if exceeded:
                if message["type"] == "http.response.start" and not started:
                    started = True
                    await self._reject(send, request_id)
                return
            if message["type"] == "http.response.start":
                started = True
                extra = [
                    (b"x-request-id", request_id.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-frame-options", b"DENY"),
                ]
                # Only add a default Cache-Control; keep any a route already set.
                existing = {name.lower() for name, _ in message.get("headers", [])}
                if b"cache-control" not in existing:
                    extra.append((b"cache-control", b"no-store"))
                message["headers"] = list(message.get("headers", [])) + extra
            await send(message)

        await self.app(scope, limited_receive, send_with_headers)
        # The app may have sent nothing after the cutoff, so send the 413 ourselves.
        if exceeded and not started:
            await self._reject(send, request_id)

    # Send a 413 "request body is too large" response.
    @staticmethod
    async def _reject(send: Send, request_id: str) -> None:
        body = b'{"detail":"Request body is too large."}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"x-request-id", request_id.encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
