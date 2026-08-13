from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import importlib.util
import json
import os

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "vercel" / "public"
API_PATH = ROOT / "vercel" / "api" / "index.py"
spec = importlib.util.spec_from_file_location("globalcommerceiq_api", API_PATH)
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC), **kwargs)

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api"):
            view = "overview"
            if "view=" in self.path: view = self.path.split("view=", 1)[1].split("&", 1)[0]
            self._json(api.response_payload(view, api.load_data())); return
        super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api"):
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._json(api.answer_question(str(payload.get("question", "")))); return
            except Exception as exc:
                self._json({"error": str(exc)}, 400); return
        self.send_error(404)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    print(f"GlobalCommerceIQ running at http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

