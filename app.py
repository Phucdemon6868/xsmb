#!/usr/bin/env python3
"""Local web app: python app.py, then http://127.0.0.1:8765"""
import sys, json, logging, threading, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
ROOT = Path(__file__).parent
(ROOT / "reports").mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / "reports/app.log", encoding="utf-8")])
import daily

PORT = 8765
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def run(self, fn):
        try:
            with LOCK:
                self.send(200, fn())
        except ValueError as e:
            self.send(400, {"error": str(e)})
        except Exception as e:
            logging.exception("request failed")
            self.send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.send(403, {"error": "forbidden"})
        if self.path == "/":
            return self.send(200, (ROOT / "web/index.html").read_bytes(), "text/html")
        routes = {"/api/status": lambda: daily.status(), "/api/history": daily.history}
        if self.path in routes:
            return self.run(routes[self.path])
        self.send(404, {"error": "not found"})

    def do_POST(self):
        # only this page may call: a web site elsewhere cannot set the custom header without permission
        if self.headers.get("Host") not in HOSTS or self.headers.get("X-App") != "xsmb":
            return self.send(403, {"error": "forbidden"})
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(min(size, 10000)) or b"{}")
        if self.path == "/api/predict":
            def go():
                msg = daily.update()
                return dict(daily.predict(force=bool(body.get("force"))), update_message=msg)
            return self.run(go)
        if self.path == "/api/result":
            def add():
                daily.add_result(str(body.get("date", "")), str(body.get("numbers", "")))
                return {"ok": True}
            return self.run(add)
        self.send(404, {"error": "not found"})


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print("Ứng dụng đang chạy sẵn:", url)
        webbrowser.open(url)
        sys.exit()
    print("Mở trình duyệt tại", url, "- giữ cửa sổ này mở khi dùng.")
    if "--no-browser" not in sys.argv:
        threading.Timer(1, webbrowser.open, [url]).start()
    server.serve_forever()
