"""
Lightweight launcher for the WebRTC backend on GCP.
Keeps server.py unchanged for local use; this file just wires the same app
with the usual host/port environment variables.
"""

import os
from aiohttp import web

# Reuse the existing app factory and startup hooks from server.py
from server import create_app  # noqa: E402


def main():
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8080))
    app = create_app()
    web.run_app(app, host=host, port=port)


if __name__ == "__main__":
    main()
