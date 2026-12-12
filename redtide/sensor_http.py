"""Loopback bridge for trusted station adapters; no public listener."""
import hmac
import json
from http.server import BaseHTTPRequestHandler, HTTPServer


def server(port, token, ingest):
    if not token or not token.isascii():
        raise ValueError("set REDTIDE_GATEWAY_TOKEN to a nonempty ASCII token")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/observations":
                return self.send_error(404)
            auth = self.headers.get("Authorization", "")
            if not auth.isascii() or not hmac.compare_digest(auth, "Bearer " + token):
                return self.send_error(401)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 16384:
                    return self.send_error(413)
                packet = json.loads(self.rfile.read(n))
                result = ingest(packet)
                body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError, FileNotFoundError):
                return self.send_error(422, "Invalid observation")
            except Exception:
                return self.send_error(500, "Adapter processing failed")
            self.send_response(200 if result["duplicate"] else 201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class LocalServer(HTTPServer):
        def get_request(self):
            conn, addr = super().get_request()
            conn.settimeout(10)
            return conn, addr

    return LocalServer(("127.0.0.1", port), Handler)
