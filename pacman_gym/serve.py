"""Static server for the browser demo (pacman_gym/web), a drop-in for `python -m http.server`.

http.server takes MIME types from the OS (the Windows registry), where .js/.mjs can be text/plain on a fresh install,
and browsers refuse to load ES modules served that way. This pins the types the demo needs on every platform.

    python -m pacman_gym.serve [--port 8001] [--bind 127.0.0.1] [--directory pacman_gym/web]
"""
import argparse, functools, os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json",
         ".html": "text/html", ".css": "text/css"}


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **TYPES}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--directory", default=WEB)
    a = ap.parse_args(argv)
    handler = functools.partial(Handler, directory=a.directory)
    with ThreadingHTTPServer((a.bind, a.port), handler) as srv:
        print(f"Serving {a.directory} at http://{a.bind}:{a.port}/ (Ctrl+C to stop)", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
