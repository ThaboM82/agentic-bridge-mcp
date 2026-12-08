"""AgenticBridge compatibility HTTP API routes.


This package aggregates the repaired compatibility route modules into a single
FastAPI router.


The aggregated router is imported by `app.api` and registered by the FastAPI
application. Each compatibility route module must expose a module-level
`router` instance.


Security and reliability rules:
- Route modules are responsible for their own authentication, authorization,
  tenant isolation, validation, and rate limiting.
- This package performs no business logic.
- Route registration order is stable and explicit.
- No customer content, credentials, prompts, model completions, embeddings,
  generated code, or internal implementation details are exposed here.
"""


from __future__ import annotations


from typing import Final


from fastapi import APIRouter


from app.api.routes.cms import router as cms_router
from app.api.routes.documents import router as documents_router
from app.api.routes.figma import router as figma_router
from app.api.routes.health import router as health_router
from app.api.routes.wordpress import router as wordpress_router
from app.api.routes.workflows import router as workflows_router


api_router: Final[APIRouter] = APIRouter()


api_router.include_router(
    cms_router,
)


api_router.include_router(
    documents_router,
)


api_router.include_router(
    figma_router,
)


api_router.include_router(
    health_router,
)


api_router.include_router(
    wordpress_router,
)


api_router.include_router(
    workflows_router,
)


__all__ = [
    "api_router",
    "cms_router",
    "documents_router",
    "figma_router",
    "health_router",
    "wordpress_router",
    "workflows_router",
]