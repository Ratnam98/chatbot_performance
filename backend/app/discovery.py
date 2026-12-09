"""Browser discovery: visit the chatbot page and summarise what it visibly offers.

The extracted text is untrusted page content. It is passed to generation as data only.
"""

import asyncio
import ipaddress
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

from .config import Settings
from .provider import AIError
from .schemas import ChatSignals, DiscoveryResponse

MAX_CONTEXT_CHARS = 12000
SKIPPED_RESOURCES = {"image", "media", "font"}
MAX_FRAMES = 6

# Hostname fragments of common embedded chat widgets. Detection is a hint, not proof.
WIDGET_PROVIDERS = {
    "intercom": "Intercom",
    "drift": "Drift",
    "zendesk": "Zendesk",
    "zdassets": "Zendesk",
    "tawk.to": "Tawk.to",
    "crisp.chat": "Crisp",
    "livechatinc": "LiveChat",
    "hubspot": "HubSpot",
    "freshchat": "Freshchat",
    "tidio": "Tidio",
    "botpress": "Botpress",
    "voiceflow": "Voiceflow",
    "kommunicate": "Kommunicate",
    "chatbase": "Chatbase",
}
CHAT_WORDS = ("chat", "message", "ask", "question", "assistant", "type here", "how can we help")

EXTRACT_SCRIPT = """
(includeBody) => {
  const clean = s => (s || '').replace(/\\s+/g, ' ').trim();
  const meta = n => document.querySelector(`meta[name="${n}"], meta[property="${n}"]`)?.content || '';
  const visible = el => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
  const pick = (sel, fn, max) => [...document.querySelectorAll(sel)].filter(visible).map(fn).map(clean).filter(Boolean).slice(0, max);
  return {
    title: clean(document.title),
    description: clean(meta('description') || meta('og:description')),
    language: clean(document.documentElement.lang),
    headings: pick('h1, h2, h3', e => e.innerText, 30),
    inputs: pick('textarea, input[type=text], input[type=search], input:not([type]), [contenteditable=true], [role=textbox]',
                 e => e.getAttribute('placeholder') || e.getAttribute('aria-label') || e.getAttribute('title') || e.innerText, 10),
    buttons: pick('button, [role=button], input[type=submit]',
                  e => e.innerText || e.value || e.getAttribute('aria-label') || e.getAttribute('title'), 40),
    iframes: [...document.querySelectorAll('iframe')].map(f => f.src).filter(Boolean).slice(0, 10),
    scripts: [...document.querySelectorAll('script[src]')].map(s => s.src).slice(0, 60),
    body: includeBody ? clean(document.body?.innerText).slice(0, 20000) : '',
  };
}
"""


class DiscoveryError(AIError):
    pass


@dataclass
class _VisitState:
    dns_cache: dict = field(default_factory=dict)
    blocked_hosts: set = field(default_factory=set)


def is_public_ip(value: str) -> bool:
    try:
        return ipaddress.ip_address(value.split("%", 1)[0]).is_global
    except ValueError:
        return False


def _dedupe(items, limit):
    seen, result = set(), []
    for item in items:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result[:limit]


def build_context(final_url: str, page: dict, signals: ChatSignals) -> str:
    """Compose a bounded, labelled description of the page for scenario generation."""
    lines = [f"Discovered page: {final_url}"]
    if page["title"]:
        lines.append(f"Title: {page['title']}")
    if page["description"]:
        lines.append(f"Description: {page['description']}")
    if page["language"]:
        lines.append(f"Declared page language: {page['language']}")
    if page["headings"]:
        lines.append("Headings: " + " | ".join(page["headings"]))
    if signals.input_hints:
        lines.append("Text input hints: " + " | ".join(signals.input_hints))
    if signals.widget_providers:
        lines.append("Embedded chat widgets detected: " + ", ".join(signals.widget_providers))
    if page["buttons"]:
        lines.append("Buttons: " + " | ".join(page["buttons"]))
    header = "\n".join(lines)
    remaining = MAX_CONTEXT_CHARS - len(header) - 40
    body = page["body"]
    if body and remaining > 200:
        excerpt = body[:remaining]
        header += "\nVisible text excerpt: " + excerpt + (" …" if len(body) > remaining else "")
    return header[:MAX_CONTEXT_CHARS]


class BrowserDiscoverer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._slots = asyncio.Semaphore(settings.discovery_max_concurrent_pages)
        self._lock = asyncio.Lock()
        self._playwright = None
        self._browser = None

    async def _get_browser(self):
        async with self._lock:
            if self._browser is None or not self._browser.is_connected():
                try:
                    if self._playwright is None:
                        self._playwright = await async_playwright().start()
                    self._browser = await self._playwright.chromium.launch(headless=True)
                except PlaywrightError:
                    raise DiscoveryError(
                        "discovery_unavailable",
                        "The discovery browser could not start. Run: python -m playwright install chromium",
                        503,
                    ) from None
            return self._browser

    @asynccontextmanager
    async def _slot(self):
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=2)
        except asyncio.TimeoutError:
            raise DiscoveryError("discovery_busy", "Discovery is busy. Retry shortly.", 503) from None
        try:
            yield
        finally:
            self._slots.release()

    async def _host_allowed(self, host: str | None, state: _VisitState) -> bool:
        if not host:
            return False
        if self.settings.discovery_allow_private_hosts:
            return True
        if host not in state.dns_cache:
            if is_public_ip(host.strip("[]")):
                state.dns_cache[host] = True
            else:
                try:
                    infos = await asyncio.get_running_loop().getaddrinfo(host, None)
                    state.dns_cache[host] = bool(infos) and all(is_public_ip(info[4][0]) for info in infos)
                except OSError:
                    state.dns_cache[host] = False
        return state.dns_cache[host]

    async def _route(self, route, state: _VisitState):
        request = route.request
        if request.resource_type in SKIPPED_RESOURCES:
            await route.abort()
            return
        parts = urlsplit(request.url)
        if parts.scheme not in ("http", "https") or not await self._host_allowed(parts.hostname, state):
            state.blocked_hosts.add(parts.hostname or parts.scheme)
            await route.abort("blockedbyclient")
            return
        await route.continue_()

    async def discover(self, url: str) -> DiscoveryResponse:
        state = _VisitState()
        host = urlsplit(url).hostname
        if not await self._host_allowed(host, state):
            raise DiscoveryError(
                "discovery_blocked_url",
                "Discovery only visits public internet addresses. The URL is private, local or unresolvable.",
                400,
            )
        async with self._slot():
            browser = await self._get_browser()
            started = time.perf_counter()
            try:
                return await asyncio.wait_for(
                    self._visit(browser, url, state, started), timeout=self.settings.discovery_timeout_seconds
                )
            except asyncio.TimeoutError:
                raise DiscoveryError("discovery_timeout", "The chatbot page did not load in time.", 504) from None

    async def _visit(self, browser, url: str, state: _VisitState, started: float) -> DiscoveryResponse:
        context = await browser.new_context(service_workers="block", accept_downloads=False)
        try:
            await context.route("**/*", lambda route: self._route(route, state))
            page = await context.new_page()
            try:
                response = await page.goto(url, wait_until="domcontentloaded")
            except PlaywrightError:
                raise DiscoveryError("discovery_unreachable", "The chatbot page could not be loaded.", 502) from None
            final_url = page.url
            # Route interception does not see redirect hops; re-check where we actually landed.
            if not await self._host_allowed(urlsplit(final_url).hostname, state):
                raise DiscoveryError("discovery_blocked_url", "The page redirected to a non-public address.", 400)
            status = response.status if response is not None else None
            if status is not None and status >= 400:
                raise DiscoveryError("discovery_http_error", f"The chatbot page returned HTTP {status}.", 502)
            try:
                # Many chat widgets load after DOMContentLoaded; give them a short window.
                await page.wait_for_load_state("networkidle", timeout=5000)
            except PlaywrightTimeoutError:
                pass
            main = await page.evaluate(EXTRACT_SCRIPT, True)
            frame_data = []
            for frame in page.frames[1:MAX_FRAMES]:
                try:
                    frame_data.append(await frame.evaluate(EXTRACT_SCRIPT, False))
                except PlaywrightError:
                    continue  # Detached or inaccessible frames are skipped.
        finally:
            await context.close()

        return self._summarise(url, final_url, status, main, frame_data, state, started)

    def _summarise(self, url, final_url, status, main, frame_data, state, started) -> DiscoveryResponse:
        inputs = _dedupe(main["inputs"] + [i for f in frame_data for i in f["inputs"]], 10)
        main["buttons"] = _dedupe(main["buttons"] + [b for f in frame_data for b in f["buttons"]], 40)
        sources = " ".join(main["iframes"] + main["scripts"] + [final_url]).casefold()
        providers = sorted({name for key, name in WIDGET_PROVIDERS.items() if key in sources})
        chat_inputs = [i for i in inputs if any(word in i.casefold() for word in CHAT_WORDS)]
        signals = ChatSignals(
            chat_input_detected=bool(chat_inputs),
            input_hints=inputs,
            widget_providers=providers,
        )
        warnings = []
        if not signals.chat_input_detected and not providers:
            warnings.append(
                "No chat input or known chat widget was detected. The widget may open on interaction "
                "or require sign-in; scenarios are based on the page content only."
            )
        if len(main["body"]) < 200 and not main["headings"]:
            warnings.append("The page shows very little visible text, so the discovered context is thin.")
        if state.blocked_hosts:
            warnings.append(f"{len(state.blocked_hosts)} non-public or non-HTTP resource host(s) were blocked.")
        return DiscoveryResponse(
            requested_url=url,
            final_url=final_url,
            http_status=status,
            title=main["title"][:500] or None,
            description=main["description"][:1000] or None,
            language=main["language"][:50] or None,
            signals=signals,
            context=build_context(final_url, main, signals),
            warnings=warnings,
            elapsed_ms=round((time.perf_counter() - started) * 1000),
        )

    async def close(self):
        if self._browser is not None:
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()
