"""Health HTTP API routes.

This module exposes liveness and readiness endpoints for the application. It
is designed to be included by the application router and remains compatible
with the legacy ``app.api.routes`` import path.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(
    prefix="/health",
    tags=["Health"],
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "One or more critical dependencies are unhealthy.",
        },
    },
)


class HealthStatus(StrEnum):
    """Canonical health status values."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


class DependencyStatus(BaseModel):
    """Health status for a single application dependency."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[
        str,
        Field(
            min_length=1,
            max_length=100,
            description="Dependency name.",
            examples=["database", "redis", "llm-provider"],
        ),
    ]
    status: Annotated[
        HealthStatus,
        Field(description="Dependency health status."),
    ]
    latency_ms: Annotated[
        float | None,
        Field(
            default=None,
            ge=0,
            description="Dependency check latency in milliseconds.",
        ),
    ]
    detail: Annotated[
        str | None,
        Field(
            default=None,
            max_length=500,
            description="Safe, non-sensitive health detail.",
        ),
    ]


class HealthResponse(BaseModel):
    """Application health response."""

    model_config = ConfigDict(extra="forbid")

    status: Annotated[
        HealthStatus,
        Field(description="Aggregate application health status."),
    ]
    version: Annotated[
        str,
        Field(
            min_length=1,
            max_length=50,
            description="Application version.",
        ),
    ]
    environment: Annotated[
        str,
        Field(
            min_length=1,
            max_length=50,
            description="Deployment environment name.",
            examples=["development", "staging", "production"],
        ),
    ]
    uptime_seconds: Annotated[
        float,
        Field(
            ge=0,
            description="Seconds since application process start.",
        ),
    ]
    checked_at: Annotated[
        datetime,
        Field(description="Health-check timestamp in UTC."),
    ]
    dependencies: Annotated[
        list[DependencyStatus],
        Field(
            default_factory=list,
            description="Status of checked application dependencies.",
        ),
    ]


class LivenessResponse(BaseModel):
    """Minimal liveness response."""

    model_config = ConfigDict(extra="forbid")

    status: Annotated[
        Literal[HealthStatus.HEALTHY],
        Field(description="Process liveness status."),
    ]


_PROCESS_START_MONOTONIC = time.monotonic()
_PROCESS_STARTED_AT = datetime.now(timezone.utc)


@runtime_checkable
class HealthCheckProtocol(Protocol):
    """Contract for a named dependency health check."""

    name: str
    critical: bool

    async def check(self) -> tuple[HealthStatus, float | None, str | None]:
        """Return dependency status, latency, and a safe detail message."""


class DatabaseHealthCheck:
    """Health check for the configured database dependency."""

    name = "database"
    critical = True

    async def check(self) -> tuple[HealthStatus, float | None, str | None]:
        """Check database connectivity without exposing connection details."""

        started_at = time.perf_counter()

        try:
            from app.core.database import database_health

            healthy = await database_health()
        except Exception:
            return HealthStatus.UNHEALTHY, None, "Database health check failed."

        latency_ms = (time.perf_counter() - started_at) * 1_000

        if healthy:
            return HealthStatus.HEALTHY, latency_ms, None

        return HealthStatus.UNHEALTHY, latency_ms, "Database is not reachable."


class CacheHealthCheck:
    """Health check for the configured cache dependency."""

    name = "cache"
    critical = False

    async def check(self) -> tuple[HealthStatus, float | None, str | None]:
        """Check cache connectivity without exposing connection details."""

        started_at = time.perf_counter()

        try:
            from app.core.cache import cache_health

            healthy = await cache_health()
        except ImportError:
            return HealthStatus.HEALTHY, None, "Cache health check is not configured."
        except Exception:
            return HealthStatus.UNHEALTHY, None, "Cache health check failed."

        latency_ms = (time.perf_counter() - started_at) * 1_000

        if healthy:
            return HealthStatus.HEALTHY, latency_ms, None

        return HealthStatus.UNHEALTHY, latency_ms, "Cache is not reachable."


async def get_health_checks() -> list[HealthCheckProtocol]:
    """Return the health checks enabled for the current deployment."""

    checks: list[HealthCheckProtocol] = []

    if os.getenv("HEALTH_CHECK_DATABASE", "true").strip().lower() != "false":
        checks.append(DatabaseHealthCheck())

    if os.getenv("HEALTH_CHECK_CACHE", "true").strip().lower() != "false":
        checks.append(CacheHealthCheck())

    return checks


HealthChecksDependency = Annotated[
    list[HealthCheckProtocol],
    Depends(get_health_checks),
]


def _aggregate_status(
    dependency_statuses: list[DependencyStatus],
) -> HealthStatus:
    """Determine aggregate health from dependency statuses."""

    if any(
        dependency.status is HealthStatus.UNHEALTHY
        for dependency in dependency_statuses
    ):
        return HealthStatus.UNHEALTHY

    if any(
        dependency.status is HealthStatus.DEGRADED
        for dependency in dependency_statuses
    ):
        return HealthStatus.DEGRADED

    return HealthStatus.HEALTHY


async def _run_health_checks(
    checks: list[HealthCheckProtocol],
) -> list[DependencyStatus]:
    """Run dependency checks concurrently and safely."""

    import asyncio

    async def evaluate(check: HealthCheckProtocol) -> DependencyStatus:
        try:
            dependency_status, latency_ms, detail = await check.check()
        except Exception:
            dependency_status = HealthStatus.UNHEALTHY
            latency_ms = None
            detail = "Health check failed."

        return DependencyStatus(
            name=check.name,
            status=dependency_status,
            latency_ms=latency_ms,
            detail=detail,
        )

    return list(await asyncio.gather(*(evaluate(check) for check in checks)))


@router.get(
    "",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    response_model_exclude_none=True,
    summary="Application health",
    description=(
        "Returns aggregate application health, dependency status, uptime, and "
        "safe operational metadata."
    ),
)
async def get_health(
    response: Response,
    checks: HealthChecksDependency,
) -> HealthResponse:
    """Return detailed application health."""

    dependency_statuses = await _run_health_checks(checks)
    aggregate_status = _aggregate_status(dependency_statuses)

    if aggregate_status is HealthStatus.UNHEALTHY:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=aggregate_status,
        version=os.getenv("APP_VERSION", "1.0.0"),
        environment=os.getenv("APP_ENVIRONMENT", "development"),
        uptime_seconds=max(0.0, time.monotonic() - _PROCESS_START_MONOTONIC),
        checked_at=datetime.now(timezone.utc),
        dependencies=dependency_statuses,
    )


@router.get(
    "/live",
    response_model=LivenessResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness probe",
    description=(
        "Returns whether the application process is running. This endpoint does "
        "not check external dependencies."
    ),
)
async def get_liveness() -> LivenessResponse:
    """Return process liveness."""

    return LivenessResponse(status=HealthStatus.HEALTHY)


@router.get(
    "/ready",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    response_model_exclude_none=True,
    summary="Readiness probe",
    description=(
        "Returns whether the application is ready to serve traffic, including "
        "the status of configured critical dependencies."
    ),
)
async def get_readiness(
    response: Response,
    checks: HealthChecksDependency,
) -> HealthResponse:
    """Return application readiness."""

    dependency_statuses = await _run_health_checks(checks)
    aggregate_status = _aggregate_status(dependency_statuses)

    if aggregate_status is HealthStatus.UNHEALTHY:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status=aggregate_status,
        version=os.getenv("APP_VERSION", "1.0.0"),
        environment=os.getenv("APP_ENVIRONMENT", "development"),
        uptime_seconds=max(0.0, time.monotonic() - _PROCESS_START_MONOTONIC),
        checked_at=datetime.now(timezone.utc),
        dependencies=dependency_statuses,
    )


__all__ = ["router"]