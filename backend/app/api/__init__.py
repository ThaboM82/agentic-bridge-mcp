"""AgenticBridge HTTP API package.


This package exposes the application's legacy HTTP routers and aggregates the
compatibility route modules under ``app.api.routes`` into a single router.

The legacy routers remain the primary application interface. The compatibility
router is available as ``routes_api_router`` for applications that want to use
the newer ``app.api.routes`` modules without replacing the legacy API surface.
"""


from __future__ import annotations


from app.api.approvals import router as approvals_router
from app.api.artifacts import router as artifacts_router
from app.api.audit import router as audit_router
from app.api.briefs import router as briefs_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.retrieval import router as retrieval_router
from app.api.usage import router as usage_router
from app.api.users import router as users_router
from app.api.workflow_router import router as workflow_router


from app.api.routes import api_router as routes_api_router


__all__ = [
    "approvals_router",
    "artifacts_router",
    "audit_router",
    "briefs_router",
    "documents_router",
    "health_router",
    "retrieval_router",
    "usage_router",
    "users_router",
    "workflow_router",
    "routes_api_router",
]