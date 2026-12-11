"""One provider generation per reserved CLI launch on the two pilot routes."""

from contextlib import contextmanager
from http.client import HTTPException, HTTPSConnection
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


def attests_reserved_tier(receipt, key, model, reasoning_effort):
    return (model in PILOT_MODELS and bool(reasoning_effort)
            and isinstance(receipt, dict) and receipt.get("attempt_key") == list(key)
            and receipt.get("requested_model_on_wire") == model
            and receipt.get("requested_effort_on_wire") == reasoning_effort
            and receipt.get("effort_attestation_scope") == "requested_on_wire")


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


class _ChunkTrailerTracker:
    """Wrap HTTPResponse.fp for chunked streams so premature EOF in the final chunk/trailer is detected."""

    def __init__(self, fp):
        self._fp = fp
        self.eof_in_readline = False
        self.last_line = b""

    def readline(self, *args, **kwargs):
        line = self._fp.readline(*args, **kwargs)
        if not line:
            self.eof_in_readline = True
        else:
            self.last_line = line
        return line

    def __getattr__(self, name):
        return getattr(self._fp, name)


class OneResponse:
    """Admit at most one request even if the CLI retries internally or in parallel."""

    def __init__(self, model, reasoning_effort, attempt_key):
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.lock = threading.Lock()
        self.sent = False
        self.done = threading.Event()
        self.attestation = {
            "attempt_key": list(attempt_key),
            "requested_model_on_wire": None, "requested_effort_on_wire": None,
            "served_model": None, "provider_request_id": None,
            "effort_attestation_scope": "requested_on_wire",
            "blocked_second_request": False, "wire_usage": None, "wire_usage_conflict": False,
            "wire_observation_complete": False,
        }

    def snapshot_attestation(self):
        with self.lock:
            return dict(self.attestation)

    def prepare(self, body, headers):
        if self.model not in PILOT_MODELS or body.get("model") != self.model:
            raise ValueError("Unaudited provider model")
        reasoning = body.get("reasoning")
        if (not self.reasoning_effort or not isinstance(reasoning, dict)
                or reasoning.get("effort") != self.reasoning_effort):
            raise ValueError("Provider reasoning effort differs from the reserved attempt")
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
        # OpenAI Platform API supports max_output_tokens + /input_tokens preflight;
        # ChatGPT Codex OAuth backend rejects max_output_tokens and has no /input_tokens route
        # (enforced via MAX_REQUEST_BYTES preflight + strict post-receipt token bounds).
        if host == "api.openai.com":
            body.update(max_output_tokens=MAX_PROVIDER_OUTPUT_TOKENS, tools=[])
        else:
            body.update(tools=[])
            body.pop("max_output_tokens", None)
        body.pop("tool_choice", None)
        forwarded = {"Authorization": auth, "Content-Type": "application/json", "Accept": "text/event-stream"}
        if account:
            forwarded["ChatGPT-Account-ID"] = account
        for key in ("OpenAI-Beta", "User-Agent", "originator", "OpenAI-Organization", "OpenAI-Project"):
            if headers.get(key):
                forwarded[key] = headers[key]
        with self.lock:
            if self.sent:
                self.attestation["blocked_second_request"] = True
                raise ValueError("Provider request already dispatched for this launch")
            self.sent = True
        return host, path, json.dumps(body).encode(), forwarded

    def dispatch(self, body, headers, timeout, client):
        host, path, data, forwarded = self.prepare(body, headers)
        upstream = HTTPSConnection(host, timeout=timeout)
        try:
            if host == "api.openai.com":
                try:
                    count_before_generation(upstream, path, data, forwarded)
                except (ValueError, AttributeError, TypeError):
                    client.send_error(422, "Provider input count unavailable or over budget")
                    return
            elif len(data) > MAX_REQUEST_BYTES:
                client.send_error(422, "Provider input count unavailable or over budget")
                return
            upstream.request("POST", path, data, forwarded)
            with self.lock:
                self.attestation.update(requested_model_on_wire=body["model"],
                                        requested_effort_on_wire=body["reasoning"]["effort"])
            response = upstream.getresponse()
            with self.lock:
                self.attestation["provider_request_id"] = response.getheader("x-request-id") or response.getheader("request-id")
                self.attestation["served_model"] = (response.getheader("openai-model") or response.getheader("x-served-model")
                                                    or response.getheader("x-openai-model") or response.getheader("x-model"))
            content_type = response.getheader("Content-Type", "text/event-stream")
            client.send_response(response.status)
            client.send_header("Content-Type", content_type)
            client.end_headers()
            complete = self._forward_body(response, content_type, client.wfile)
            if complete:
                with self.lock:
                    self.attestation["wire_observation_complete"] = True
        finally:
            upstream.close()
            self.done.set()

    def _observe_event(self, data):
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeError):
            return
        if not isinstance(obj, dict):
            return
        # A JSON response is the envelope itself. Responses SSE events nest it.
        envelope = obj.get("response", obj)
        if not isinstance(envelope, dict):
            return
        with self.lock:
            if isinstance(envelope.get("model"), str) and envelope["model"]:
                self.attestation["served_model"] = envelope["model"]
            if obj.get("type") not in (None, "response.completed", "response.incomplete", "response.failed"):
                return
            if "usage" in envelope and envelope["usage"] is not None:
                usage = envelope["usage"]
                if not isinstance(usage, dict):
                    self.attestation["wire_usage_conflict"] = True
                else:
                    previous = self.attestation["wire_usage"]
                    if previous is None:
                        self.attestation["wire_usage"] = usage.copy()
                    # Dict equality would accept a changed token count such as true in place of 1.
                    elif json.dumps(previous, sort_keys=True) != json.dumps(usage, sort_keys=True):
                        self.attestation["wire_usage_conflict"] = True

    def _forward_body(self, response, content_type, output):
        total_bytes = 0
        trailer_tracker = None
        if getattr(response, "chunked", False) and getattr(response, "fp", None) is not None:
            trailer_tracker = _ChunkTrailerTracker(response.fp)
            response.fp = trailer_tracker
        try:
            if "application/json" in content_type.lower():
                body = response.read()
                total_bytes = len(body)
                self._observe_event(body)
                output.write(body)
            elif "text/event-stream" in content_type.lower():
                event_data = []

                def consume_line(line):
                    field = line.rstrip(b"\r\n")
                    if field.startswith(b"data:"):
                        event_data.append(field[5:].lstrip(b" "))
                    elif not field and event_data:
                        self._observe_event(b"\n".join(event_data))
                        event_data.clear()

                if hasattr(response, "read1"):
                    pending = b""
                    while chunk := response.read1(65536):
                        total_bytes += len(chunk)
                        output.write(chunk)
                        pending += chunk
                        while (nl := pending.find(b"\n")) >= 0:
                            consume_line(pending[:nl + 1])
                            pending = pending[nl + 1:]
                    if pending:
                        consume_line(pending)
                else:
                    for line in response:
                        total_bytes += len(line)
                        consume_line(line)
                        output.write(line)
                if event_data:
                    self._observe_event(b"\n".join(event_data))
            else:
                while chunk := response.read1(65536):
                    total_bytes += len(chunk)
                    output.write(chunk)
        except HTTPException:
            return False
        declared = response.getheader("Content-Length")
        if declared is not None:
            try:
                expected = int(declared)
            except (TypeError, ValueError):
                return False
            if expected < 0 or total_bytes != expected:
                return False
        remaining = getattr(response, "length", None)
        if isinstance(remaining, int) and remaining > 0:
            return False
        if getattr(response, "chunked", False):
            if not response.isclosed():
                return False
            if trailer_tracker is not None and (
                    trailer_tracker.eof_in_readline or trailer_tracker.last_line not in (b"\r\n", b"\n")):
                return False
        return True


@contextmanager
def bounded_provider(cmd, timeout, gate):
    """Point the isolated CLI at a private one-request HTTP provider; never follow redirects."""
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
                gate.dispatch(json.loads(self.rfile.read(length)), self.headers, timeout, self)
            except (ValueError, TypeError, AttributeError):
                self.send_error(400)
            except OSError:
                self.close_connection = True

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
            if gate.sent:
                gate.done.wait(timeout=min(2.0, timeout))
