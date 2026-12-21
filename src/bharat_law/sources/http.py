"""A polite, allowlisted HTTP client for the acquisition layer.

- every URL (and every redirect hop) is checked against the source allowlist before a request;
- requests to one host are spaced by ``min_interval_s``;
- 429, 5xx and transport errors are retried with backoff 2, 4, 8 s (or a longer ``Retry-After``);
- downloads go to ``<dest>.part``, resume with an HTTP Range request, and are checked against the
  expected file type before they are renamed into place.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import httpx

from bharat_law.core.config import SourcesSettings
from bharat_law.core.logging import get_logger
from bharat_law.sources.registry import SourceRegistry

logger = get_logger(__name__)

Kind = Literal["pdf", "html", "tar", "parquet", "json", "any"]
_MAX_REDIRECTS = 5
_CONTENT_RANGE = re.compile(r"bytes\s+(?:(?P<start>\d+)-\d+|\*)/(?P<total>\d+|\*)")
_CHUNK = 1 << 20


class FetchError(RuntimeError):
    def __init__(self, message: str, *, url: str, status: int | None = None) -> None:
        super().__init__(f"{message} ({url})")
        self.url = url
        self.status = status


class UnexpectedContent(FetchError):
    """The server answered, but not with the kind of file that was asked for (e.g. an HTML error page)."""


def _retry_after_seconds(value: str | None) -> float:
    if value and value.strip().isdigit():
        return float(value.strip())
    return 0.0


def _matches_kind(head: bytes, kind: Kind) -> bool:
    if kind == "pdf":
        return b"%PDF-" in head[:1024]
    if kind == "tar":
        return head[257:262] == b"ustar"
    if kind == "parquet":
        return head[:4] == b"PAR1"
    return True


class PoliteClient:
    def __init__(
        self,
        settings: SourcesSettings,
        registry: SourceRegistry,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        json_cache_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self._sleep = sleep
        self._clock = clock
        self._json_cache_dir = json_cache_dir
        self._last: dict[str, float] = {}
        self._client = httpx.Client(
            transport=transport,
            timeout=settings.timeout_s,
            follow_redirects=False,  # each hop is checked against the allowlist here
            headers={"User-Agent": settings.user_agent},
        )

    # -- plumbing -----------------------------------------------------------------------------------
    def _pace(self, host: str) -> None:
        last = self._last.get(host)
        if last is not None:
            wait = self.settings.min_interval_s - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)

    def _send_once(self, url: str, headers: dict[str, str] | None, stream: bool) -> httpx.Response:
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            self.registry.validate_url(current)
            host = httpx.URL(current).host
            self._pace(host)
            request = self._client.build_request("GET", current, headers=headers)
            try:
                response = self._client.send(request, stream=stream)
            finally:
                self._last[host] = self._clock()
            if response.is_redirect and "location" in response.headers:
                current = str(response.url.join(response.headers["location"]))
                response.close()
                continue
            return response
        raise FetchError("too many redirects", url=url)

    def _send(self, url: str, *, headers: dict[str, str] | None = None, stream: bool = False,
              accept: frozenset[int] = frozenset()) -> httpx.Response:
        attempt = 0
        while True:
            retry_after = 0.0
            try:
                response = self._send_once(url, headers, stream)
            except httpx.TransportError as exc:
                error = FetchError(f"{type(exc).__name__}: {exc}", url=url)
            else:
                if response.status_code < 400 or response.status_code in accept:
                    return response
                status = response.status_code
                retry_after = _retry_after_seconds(response.headers.get("retry-after"))
                response.close()
                error = FetchError(f"HTTP {status}", url=url, status=status)
                if status != 429 and status < 500:
                    raise error
            if attempt >= self.settings.max_retries:
                raise error
            delay = max(2.0 ** (attempt + 1), retry_after)
            logger.warning("retrying %s in %.0f s after %s", url, delay, error)
            self._sleep(delay)
            attempt += 1

    # -- public API ---------------------------------------------------------------------------------
    def get(self, url: str) -> httpx.Response:
        response = self._send(url)
        response.read()
        return response

    def get_json(self, url: str) -> Any:
        cache_file = None
        if self._json_cache_dir is not None:
            cache_file = self._json_cache_dir / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()}.json"
            if cache_file.exists():
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if time.time() - cached["stored_at"] < self.settings.http_cache_ttl_hours * 3600:
                    return cached["data"]
        data = self.get(url).json()
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {"stored_at": time.time(), "url": url, "data": data}
            cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return data

    def download(self, url: str, dest: Path, *, kind: Kind = "any") -> int:
        """Download ``url`` to ``dest``; returns the final size in bytes.

        An interrupted download resumes from ``dest.part`` only when the server's validator (ETag or
        Last-Modified, kept in ``dest.part.etag``) is sent back with ``If-Range`` and the ``206`` answer starts
        exactly where the part file ends; anything else restarts from zero, so bytes of two versions are never
        joined. A body shorter than its advertised length is an error (the part file stays for the next run).
        """
        part = dest.with_suffix(dest.suffix + ".part")
        validator_file = dest.with_suffix(dest.suffix + ".part.etag")
        part.parent.mkdir(parents=True, exist_ok=True)
        attempt = 0
        while True:
            offset = part.stat().st_size if part.exists() else 0
            validator = validator_file.read_text(encoding="utf-8").strip() if validator_file.exists() else ""
            if offset and not validator:
                part.unlink()  # no way to prove the server still has the same file: start again
                offset = 0
            headers = {"Range": f"bytes={offset}-", "If-Range": validator} if offset else None
            response = self._send(url, headers=headers, stream=True, accept=frozenset({416}))
            try:
                expected = self._expected_size(response, offset)
                if expected is None:  # unusable range answer: restart from zero
                    part.unlink(missing_ok=True)
                    validator_file.unlink(missing_ok=True)
                    if attempt >= self.settings.max_retries:
                        raise FetchError("server keeps answering the range request inconsistently", url=url)
                    attempt += 1
                    continue
                if response.status_code != 416:
                    if response.status_code != 206:  # a full body: remember how to resume it
                        new_validator = response.headers.get("etag") or response.headers.get("last-modified")
                        if new_validator:
                            validator_file.write_text(new_validator, encoding="utf-8")
                        else:
                            validator_file.unlink(missing_ok=True)
                    mode = "ab" if response.status_code == 206 else "wb"
                    with part.open(mode) as handle:
                        for block in response.iter_bytes(_CHUNK):
                            handle.write(block)
                size = part.stat().st_size if part.exists() else 0
                if expected >= 0 and size != expected:
                    raise FetchError(f"incomplete download: {size} of {expected} bytes", url=url)
                break
            except httpx.TransportError as exc:
                if attempt >= self.settings.max_retries:
                    raise FetchError(f"{type(exc).__name__}: {exc}", url=url) from exc
                self._sleep(2.0 ** (attempt + 1))
                attempt += 1
            finally:
                response.close()
        with part.open("rb") as handle:
            head = handle.read(1024)
        if not _matches_kind(head, kind):
            part.unlink()
            validator_file.unlink(missing_ok=True)
            raise UnexpectedContent(f"expected a {kind} file, got {head[:16]!r}", url=url)
        part.replace(dest)
        validator_file.unlink(missing_ok=True)
        return dest.stat().st_size

    @staticmethod
    def _expected_size(response: httpx.Response, offset: int) -> int | None:
        """The complete file's size (-1 if unknown), or None when a range answer does not fit the part file."""
        if response.status_code in (206, 416):
            match = _CONTENT_RANGE.match(response.headers.get("content-range", ""))
            if match is None:
                return None
            start, total = match["start"], match["total"]
            if response.status_code == 416:
                return int(total) if total != "*" and int(total) == offset else None
            if start is None or int(start) != offset:
                return None
            return int(total) if total != "*" else -1
        length = response.headers.get("content-length")
        return int(length) if length and length.isdigit() else -1

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
