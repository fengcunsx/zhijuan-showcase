"""Provider-neutral Web backend with strict URL, domain, and response bounds."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from urllib.parse import urlsplit

from agent.execution.errors import ExecutionPolicyError, bounded_text


@dataclass(frozen=True)
class WebDocument:
    """Provider response data before WebBackend applies its trust bounds.

    Attributes:
        url: ``str`` final URL after redirects, e.g.
            ``"https://docs.example.com/final"``.
        content: ``str | bytes`` provider body before the backend's byte cap,
            e.g. ``"0123456789"`` in the redirect acceptance case.
        content_type: ``str`` MIME type, possibly with parameters, e.g.
            ``"text/plain; charset=utf-8"``.
        status_code: ``int`` provider status, e.g. ``200``.
        redirects: ``tuple[str, ...]`` redirect chain, e.g.
            ``("https://docs.example.com/redirect",)``.
        title: ``str`` provider-supplied title, e.g. ``"Doc"``.

    Example:
        The fake provider returns a ten-character document through one
        allowlisted redirect; WebBackend later truncates it to its five-byte
        test limit::

            document = WebDocument(
                url="https://docs.example.com/final",
                content="0123456789",
                redirects=("https://docs.example.com/redirect",),
                title="Doc",
            )
            assert len(document.content) == 10

    Args:
        url: ``str`` final allowlisted URL returned by the provider.
        content: ``str | bytes`` raw body before backend truncation.
        content_type: ``str`` provider MIME type; defaults to ``"text/plain"``.
        status_code: ``int`` provider status; defaults to ``200``.
        redirects: ``tuple[str, ...]`` URLs visited before the final URL.
        title: ``str`` page title; defaults to the empty string.
    """
    url: str
    content: str | bytes
    content_type: str = "text/plain"
    status_code: int = 200
    redirects: tuple[str, ...] = ()
    title: str = ""


class WebProvider(Protocol):
    """Port implemented by a Web search and document-fetch provider.

    Example:
        The backend calls these provider methods, then validates every URL
        returned by search/fetch before treating the content as evidence::

            provider = FakeWebProvider()
            hits = provider.search("chapter continuity notes", limit=5)
            document = provider.fetch(hits[0]["url"])
            assert document.url == "https://docs.example.com/final"
    """

    def search(self, query: str, *, limit: int) -> list[dict]:
        """Search and return provider result mappings.

        Args:
            query: ``str`` research query, e.g. ``"chapter continuity notes"``
                for evidence to inform a ch.00012 edit.
            limit: ``int`` maximum result count requested by the backend, e.g.
                ``5`` before it clamps to its configured cap.

        Returns:
            ``list[dict]`` result mappings with a URL and optional title and
            snippet; the test provider returns
            ``[{"title": "chapter continuity notes", "url": "https://docs.example.com/a", "snippet": "evidence"}]``.

        Example:
            ``hits = provider.search("chapter continuity notes", limit=5)``
        """
        ...

    def fetch(self, url: str) -> WebDocument:
        """Fetch one URL and return provider content and redirect metadata.

        Args:
            url: ``str`` provider result URL, e.g.
                ``"https://docs.example.com/a"`` from search.

        Returns:
            ``WebDocument`` with raw response text, final URL, MIME type,
            title, status, and redirect chain; the test provider returns the
            final URL ``"https://docs.example.com/final"``.

        Example:
            ``document = provider.fetch("https://docs.example.com/a")``
        """
        ...


class WebBackend:
    """Validate Web URLs and bound provider responses treated as untrusted evidence.

    Example:
        Permit research pages from ``example.com`` while capping response
        bodies; even an allowlisted redirect target is checked, and the final
        result remains labeled as untrusted evidence::

            backend = WebBackend(
                FakeWebProvider(),
                allowed_domains=("example.com",),
                max_response_bytes=5,
            )
            result = backend.fetch("https://docs.example.com/start")
            assert result["content"] == "01234"
            assert result["truncated"] is True
            assert result["trust"] == "untrusted_evidence"

    Args:
        provider: ``WebProvider | None`` search/fetch port, or ``None`` if
            web research is unavailable.
        allowed_domains: ``tuple[str, ...]`` host suffix allowlist, e.g.
            ``("example.com",)`` to admit ``docs.example.com``.
        allowed_content_types: ``tuple[str, ...]`` accepted MIME types; the
            default permits text/plain, text/html, and application/json.
        max_response_bytes: ``int`` body cap, e.g. ``5`` in the truncation test.
        max_results: ``int`` result cap, e.g. ``10`` provider search hits.
        allow_http: ``bool``; keep ``False`` so chapter research uses HTTPS only.
    """

    def __init__(
        self,
        provider: WebProvider | None,
        *,
        allowed_domains: tuple[str, ...] = (),
        allowed_content_types: tuple[str, ...] = (
            "text/plain",
            "text/html",
            "application/json",
        ),
        max_response_bytes: int = 1_000_000,
        max_results: int = 10,
        allow_http: bool = False,
    ) -> None:
        """Configure the provider, domain and content-type allowlists, and response caps.

        Args:
            provider: Optional ``WebProvider``; ``None`` keeps operations fail-closed.
            allowed_domains: Host suffixes that may be fetched.
            allowed_content_types: MIME types accepted from the provider.
            max_response_bytes: Positive response-body byte cap.
            max_results: Positive maximum number of search results.
            allow_http: Whether non-HTTPS URLs are permitted.

        Returns:
            ``None`` after storing the provider and validated policies.

        Raises:
            ValueError: If a numeric result or response limit is not positive.

        Example:
            A research Tool configured for ``docs.example.com`` and a 5-byte
            response cap stores those limits; a result from another domain is later
            rejected by URL validation.
        """
        if min(max_response_bytes, max_results) <= 0:
            raise ValueError("Web limits must be positive")
        self.provider = provider
        self.allowed_domains = tuple(domain.casefold().lstrip(".") for domain in allowed_domains)
        self.allowed_content_types = frozenset(value.casefold() for value in allowed_content_types)
        self.max_response_bytes = max_response_bytes
        self.max_results = max_results
        self.allow_http = allow_http

    def search(self, query: str, *, limit: int = 5) -> dict:
        """Search within provider and domain policy and bound returned fields.

        Args:
            query: Non-empty ``str`` research query, e.g.
                ``"chapter continuity notes"`` while preparing a chapter edit.
            limit: Positive ``int`` requested result count, clamped to
                ``max_results``; ``5`` is the default.

        Returns:
            ``dict[str, Any]`` with ``results``, ISO ``fetched_at``, and
            ``trust="untrusted_evidence"``. Each result has a validated URL,
            title capped at 500 characters, and snippet capped at 2,000. For
            the fake provider, the first result is
            ``{"title": "chapter continuity notes", "url": "https://docs.example.com/a", "snippet": "evidence"}``.

        Raises:
            ExecutionPolicyError: If provider is absent, input is invalid, or a
            result URL fails policy validation.

        Example:
            ``result = backend.search("chapter continuity notes", limit=5)``
        """
        provider = self._provider()
        if not query.strip() or limit <= 0:
            raise ExecutionPolicyError("invalid_web_search", "query and positive limit are required")
        bound = min(limit, self.max_results)
        results = provider.search(query, limit=bound)
        safe = []
        for item in results[:bound]:
            url = str(item.get("url", ""))
            self.validate_url(url)
            safe.append({
                "title": str(item.get("title", ""))[:500],
                "url": url,
                "snippet": str(item.get("snippet", ""))[:2_000],
            })
        return {
            "results": safe,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "trust": "untrusted_evidence",
        }

    def fetch(self, url: str) -> dict:
        """Fetch a URL after validating it and all provider-reported redirects.

        Args:
            url: ``str`` requested HTTPS URL, e.g.
                ``"https://docs.example.com/start"`` under the test's
                ``example.com`` domain allowlist.

        Returns:
            ``dict[str, Any]`` with ``requested_url``, final ``url``,
            ``status_code``, normalized ``content_type``, bounded ``title`` and
            ``content``, ``truncated``, redirect list, ISO ``fetched_at``, and
            ``trust="untrusted_evidence"``. With the test provider and a
            5-byte cap, content is ``"01234"`` and ``truncated`` is ``True``.

        Raises:
            ExecutionPolicyError: If URL, redirect, MIME type, or provider policy fails.

        Example:
            ``result = backend.fetch("https://docs.example.com/start")``
        """
        provider = self._provider()
        self.validate_url(url)
        document = provider.fetch(url)
        for redirected in document.redirects:
            self.validate_url(redirected)
        self.validate_url(document.url)
        content_type = document.content_type.split(";", 1)[0].strip().casefold()
        if content_type not in self.allowed_content_types:
            raise ExecutionPolicyError("content_type_denied", "Web response content type is not allowed")
        content, truncated = bounded_text(document.content, self.max_response_bytes)
        return {
            "requested_url": url,
            "url": document.url,
            "status_code": document.status_code,
            "content_type": content_type,
            "title": document.title[:500],
            "content": content,
            "truncated": truncated,
            "redirects": list(document.redirects),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "trust": "untrusted_evidence",
        }

    def validate_url(self, url: str) -> str:
        """Validate URL scheme, credentials, host, network address, and allowlist.

        Args:
            url: Candidate ``str`` URL, e.g.
                ``"https://docs.example.com/start"`` for an allowed source or
                ``"https://127.0.0.1/secret"`` for a private-network rejection.

        Returns:
            The original URL as ``str``, unchanged; for example the allowed
            docs URL is returned verbatim. A private address raises
            ``ExecutionPolicyError`` with code ``"private_network_denied"``.

        Raises:
            ExecutionPolicyError: If scheme/host/credentials/domain/network policy fails.

        Example:
            ``safe_url = backend.validate_url("https://docs.example.com/start")``
        """
        if not isinstance(url, str) or len(url) > 4_096:
            raise ExecutionPolicyError("invalid_url", "URL is missing or too long")
        parsed = urlsplit(url)
        allowed_schemes = {"https", "http"} if self.allow_http else {"https"}
        if parsed.scheme.casefold() not in allowed_schemes or not parsed.hostname:
            raise ExecutionPolicyError("url_scheme_denied", "URL scheme or host is not allowed")
        if parsed.username or parsed.password:
            raise ExecutionPolicyError("url_credentials_denied", "credentials in URLs are forbidden")
        host = parsed.hostname.casefold().rstrip(".")
        if host == "localhost" or host.endswith(".localhost"):
            raise ExecutionPolicyError("private_network_denied", "local network targets are forbidden")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise ExecutionPolicyError("private_network_denied", "non-global IP targets are forbidden")
        if not self.allowed_domains or not any(
            host == domain or host.endswith(f".{domain}") for domain in self.allowed_domains
        ):
            raise ExecutionPolicyError("domain_denied", "URL host is outside the domain allowlist")
        return url

    def _provider(self) -> WebProvider:
        """Return the configured provider or fail with a structured unavailable code.

        Returns:
            Configured ``WebProvider`` implementing search and fetch. If no
            adapter was configured, raises ``ExecutionPolicyError`` with code
            ``"web_provider_unavailable"`` before making a request.

        Raises:
            ExecutionPolicyError: If no provider was configured.

        Example:
            ``provider = backend._provider()``
        """
        if self.provider is None:
            raise ExecutionPolicyError("web_provider_unavailable", "no Web provider is configured")
        return self.provider
