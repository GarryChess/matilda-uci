"""Self-hosted Matilda developer API — a FastAPI surface over ``MatildaModel``.

See :mod:`matilda_uci.devapi.server`. Run with ``matilda-api`` (console script)
or ``uvicorn matilda_uci.devapi.server:app``. Requires the ``[api]`` extra
(``pip install matilda-uci[api]``).
"""

from __future__ import annotations

__all__ = ["create_app"]


def create_app():
    """Return the FastAPI app (imported lazily so the extra is only needed here)."""
    from .server import app

    return app
