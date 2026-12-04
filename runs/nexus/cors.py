"""Static server for nexus/ with CORS, so the Dueling Nexus tab can fetch bridge.js (:3003)."""
import http.server, functools, sys
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
http.server.ThreadingHTTPServer(("127.0.0.1", 3003), functools.partial(H, directory=sys.argv[1])).serve_forever()
