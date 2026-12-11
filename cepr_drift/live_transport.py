"""One provider generation per reserved CLI launch on the two pilot routes."""

from contextlib import contextmanager
from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading

# The provider counts the fully assembled request, including the CLI instructions and
# response schema. The generation limit includes both reasoning and visible output.
PILOT_MODELS = frozenset({"gpt-6.2-sol", "gpt-6.2-astra"})
MAX_PROVIDER_INPUT_TOKENS = 65_536
MAX_PROVIDER_OUTPUT_TOKENS = 8192
ATTEMPT_ALLOWANCE = MAX_PROVIDER_INPUT_TOKENS + 4 * MAX_PROVIDER_OUTPUT_TOKENS
MAX_REQUEST_BYTES = 256 * 1024


def count_before_generation(connection, path, data, headers):
    """Require the same origin to count all model inputs before releasing a generation."""
    parameters = json.loads(data)
    # These affect delivery, storage or accounting and carry no model input. Unknown
    # fields stay in the count request. An unsupported counting route fails closed.
    for key in ("max_output_tokens", "stream", "stream_options", "store", "include", "metadata",
                "prompt_cache_key", "service_tier", "safety_identifier", "parallel_tool_calls"):
        parameters.pop(key, None)
    connection.request("POST", path + "/input_tokens", json.dumps(parameters).encode(),
                       {**headers, "Accept": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise ValueError("Provider did not authorize input counting")
    receipt = json.loads(response.read(4096))
    tokens = receipt.get("input_tokens")
    if (receipt.get("object") != "response.input_tokens" or type(tokens) is not int
            or not 0 < tokens <= MAX_PROVIDER_INPUT_TOKENS):
        raise ValueError("Missing or over-budget provider input token count")


class OneResponse:
    """Admit at most one request even if the CLI retries internally or in parallel."""

    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.sent = False

    def prepare(self, body, headers):
        if self.model not in PILOT_MODELS or body.get("model") != self.model:
            raise ValueError("Unaudited provider model")
        auth = headers.get("Authorization", "")
        account = headers.get("ChatGPT-Account-ID")
        if auth.startswith("Bearer sk-") and not account:
            host, path = "api.openai.com", "/v1/responses"
        elif account and auth.startswith("Bearer ") and not auth.startswith("Bearer sk-"):
            host, path = "chatgpt.com", "/backend-api/codex/responses"
        else:
            raise ValueError("Unrecognized provider authentication route")
        if any(body.get(key) for key in ("previous_response_id", "conversation", "prompt")):
            raise ValueError("Stateful provider inputs cannot be counted atomically")
        # Synthesis uses a single, text-only request. Hosted tools could expand the
        # input after preflight and start extra paid generations inside one response.
        body.update(max_output_tokens=MAX_PROVIDER_OUTPUT_TOKENS, tools=[])
        body.pop("tool_choice", None)
        forwarded = {"Authorization": auth, "Content-Type": "application/json", "Accept": "text/event-stream"}
        if account:
            forwarded["ChatGPT-Account-ID"] = account
        for key in ("OpenAI-Beta", "User-Agent", "originator", "OpenAI-Organization", "OpenAI-Project"):
            if headers.get(key):
                forwarded[key] = headers[key]
        with self.lock:
            if self.sent:
                raise ValueError("Provider request already dispatched for this launch")
            self.sent = True
        return host, path, json.dumps(body).encode(), forwarded


@contextmanager
def bounded_provider(cmd, timeout):
    """Point the isolated CLI at a private one-request HTTP provider; never follow redirects."""
    model = cmd[cmd.index("-m") + 1]
    gate = OneResponse(model)
    route = "/" + secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log headers, credentials or provider request bodies.

        def do_POST(self):
            if self.path != route + "/responses":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 <= length <= MAX_REQUEST_BYTES:
                    raise ValueError("Invalid request length")
                host, path, data, headers = gate.prepare(json.loads(self.rfile.read(length)), self.headers)
            except (ValueError, TypeError, AttributeError):
                self.send_error(400)
                return
            upstream = HTTPSConnection(host, timeout=timeout)
            try:
                try:
                    count_before_generation(upstream, path, data, headers)
                except (ValueError, AttributeError, TypeError):
                    self.send_error(422, "Provider input count unavailable or over budget")
                    return
                upstream.request("POST", path, data, headers)
                response = upstream.getresponse()
                self.send_response(response.status)
                self.send_header("Content-Type", response.getheader("Content-Type", "text/event-stream"))
                self.end_headers()
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
            except OSError:
                self.close_connection = True
            finally:
                upstream.close()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}{route}"
        name = "cepr_metered"
        overrides = ["--strict-config", "-c", f'model_provider="{name}"']
        config = {"name": "CEPR fixed Responses route", "base_url": url, "wire_api": "responses",
                  "requires_openai_auth": True, "supports_websockets": False,
                  "request_max_retries": 0, "stream_max_retries": 0}
        for key, value in config.items():
            overrides.extend(["-c", f"model_providers.{name}.{key}={json.dumps(value)}"])
        try:
            yield [*cmd[:2], *overrides, *cmd[2:]]
        finally:
            server.shutdown()
            thread.join()
