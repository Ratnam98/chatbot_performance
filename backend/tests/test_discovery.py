import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.discovery import BrowserDiscoverer, DiscoveryError, is_public_ip
from backend.app.main import create_app

PAGE = b"""<!doctype html><html lang="en"><head><title>Acme Help Centre</title>
<meta name="description" content="Order tracking, returns and refunds for Acme customers.">
<script type="text/plain" src="https://widget.intercom.io/widget/abc"></script></head>
<body><h1>How can we help?</h1><h2>Returns and refunds</h2>
<p>Track your parcel, start a return within 30 days, or ask our assistant.</p>
<textarea placeholder="Ask our assistant a question"></textarea><button>Send</button>
<iframe srcdoc="<input aria-label='Chat message'><button>Start chat</button>"></iframe>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/missing":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(PAGE)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def local_site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def browser_settings(allow_private=True):
    return Settings(_env_file=None, openai_api_key="", discovery_allow_private_hosts=allow_private)


def run_discovery(url, allow_private=True):
    async def go():
        discoverer = BrowserDiscoverer(browser_settings(allow_private))
        try:
            return await discoverer.discover(url)
        finally:
            await discoverer.close()

    try:
        return asyncio.run(go())
    except DiscoveryError as exc:
        if exc.code == "discovery_unavailable":
            pytest.skip("Chromium for Playwright is not installed")
        raise


@pytest.mark.parametrize("address,public", [
    ("8.8.8.8", True), ("127.0.0.1", False), ("10.1.2.3", False), ("192.168.0.4", False),
    ("169.254.169.254", False), ("::1", False), ("fe80::1%eth0", False), ("not-an-ip", False),
])
def test_public_ip_classification(address, public):
    assert is_public_ip(address) is public


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/", "http://localhost/", "http://169.254.169.254/latest/", "http://[::1]/",
])
def test_private_urls_are_refused_without_launching_a_browser(url):
    with TestClient(create_app(browser_settings(allow_private=False))) as client:
        response = client.post("/api/v1/discovery", json={"chatbot_url": url})
        assert client.app.state.discoverer._browser is None
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "discovery_blocked_url"


def test_discovery_extracts_page_and_chat_signals(local_site):
    result = run_discovery(local_site + "/chat")
    assert result.http_status == 200
    assert result.title == "Acme Help Centre"
    assert result.language == "en"
    assert result.signals.chat_input_detected
    assert "Ask our assistant a question" in result.signals.input_hints
    assert "Chat message" in result.signals.input_hints  # read from the iframe
    assert result.signals.widget_providers == ["Intercom"]
    assert "Returns and refunds" in result.context
    assert "start a return within 30 days" in result.context
    assert len(result.context) <= 12000
    assert not any("No chat input" in w for w in result.warnings)


def test_http_error_page_is_not_used_as_context(local_site):
    with pytest.raises(DiscoveryError) as error:
        run_discovery(local_site + "/missing")
    assert error.value.code == "discovery_http_error"
