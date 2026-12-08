"""Approval-request CRUD operations.



This module creates, retrieves, lists, decides, cancels, and expires approval
requests. It enforces tenant isolation, validates identifiers and decision
metadata, and logs only non-sensitive operational metadata.
"""



from __future__ import annotations



import logging
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import UUID, uuid4



from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession



from app.core.enums import ApprovalDecision, ApprovalStatus
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ValidationError,
    WorkflowStateError,
)
from app.core.logging import bind_workflow_context
from app.crud.base import create_record, update_record
from app.models.approval import ApprovalRequestModel
from app.schemas.common import Page, PaginationParams



logger = logging.getLogger(
    "agentic_bridge.crud.approval",
)




MAX_WORKFLOW_STEP_CHARS = 200
MAX_DECISION_COMMENT_CHARS = 2_000
MAX_EXPIRATION_LIMIT_DAYS = 365




_DECISION_ALIASES = {
    "approved": ApprovalDecision.APPROVED,
    "rejected": ApprovalDecision.REJECTED,
    "request_changes": ApprovalDecision.REQUEST_CHANGES,
}




# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------



def _utc_now() -> datetime:
    """Return the current UTC time."""
    return datetime.now(timezone.utc)




# ---------------------------------------------------------------------------
# Identifier normalization
# ---------------------------------------------------------------------------



def _normalize_workflow_id(
    workflow_id: str | UUID | None,
) -> UUID | None:
    """Normalize and validate a workflow execution identifier."""
    if workflow_id is None:
        return None



    if isinstance(workflow_id, UUID):
        return workflow_id



    if not isinstance(workflow_id, str):
        raise ValidationError(
            "workflow_id must be a UUID or UUID string.",
        )



    normalized_workflow_id = workflow_id.strip()



    if not normalized_workflow_id:
        raise ValidationError(
            "workflow_id is required.",
        )



    try:
        return UUID(normalized_workflow_id)
    except ValueError as error:
        raise ValidationError(
            "workflow_id must be a valid UUID.",
        ) from error




def _normalize_approval_id(
    approval_id: str | UUID,
) -> str:
    """Normalize and validate an approval-request identifier."""
    if approval_id is None:
        raise ValidationError(
            "approval_id is required.",
        )



    if isinstance(approval_id, UUID):
        return str(approval_id)



    if not isinstance(approval_id, str):
        raise ValidationError(
            "approval_id must be a UUID or UUID string.",
        )



    normalized_approval_id = approval_id.strip()



    if not normalized_approval_id:
        raise ValidationError(
            "approval_id is required.",
        )



    try:
        return str(UUID(normalized_approval_id))
    except ValueError as error:
        raise ValidationError(
            "approval_id must be a valid UUID.",
        ) from error


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------




def _normalize_bounded_text(
    value: str | None,
) -> str | None:
    """Normalize an optional, bounded text value."""
    if value is None:
        return None




    if not isinstance(value, str):
        raise ValidationError(
            "Value must be a string.",
        )




    normalized_value = value.strip()




    if not normalized_value:
        return None




    if len(normalized_value) > MAX_DECISION_COMMENT_CHARS:
        raise ValidationError(
            f"Value must be at most "
            f"{MAX_DECISION_COMMENT_CHARS} characters.",
        )



    return normalized_value


def _normalize_reason(
    value: str | None,
) -> str | None:
    """Normalize an optional, bounded reason or identifier string."""
    return _normalize_bounded_text(value)


def _normalize_comment(
    comment: str | None,
) -> str | None:
    """Normalize an optional approval comment."""
    return _normalize_bounded_text(comment)

# ---------------------------------------------------------------------------
# Enum normalization
# ---------------------------------------------------------------------------


def _normalize_status(
    status: str | ApprovalStatus | None,
) -> ApprovalStatus | None:
    """Normalize an optional approval status."""
    if status is None:
        return None


    if isinstance(status, ApprovalStatus):
        return status



    if not isinstance(status, str):
        raise ValidationError(
            "status must be a valid approval status.",
        )



    has_leading_whitespace = status != status.lstrip()
    has_trailing_whitespace = status != status.rstrip()



    if has_leading_whitespace and has_trailing_whitespace:
        normalized_status = status.strip().lower()
    else:
        normalized_status = status.lower()



    if not normalized_status:
        raise ValidationError(
            "status must be a valid approval status.",
        )



    try:
        return ApprovalStatus(normalized_status)
    except ValueError as error:
        raise ValidationError(
            "status must be a valid approval status.",
        ) from error




def _normalize_decision(
    decision: str | ApprovalDecision,
) -> ApprovalDecision:
    """Normalize and validate an approval decision."""
    if isinstance(decision, ApprovalDecision):
        return decision



    if not isinstance(decision, str):
        raise ValidationError(
            "decision must be a valid approval decision.",
        )



    normalized_decision = decision.strip().lower()



    normalized_decision_value = _DECISION_ALIASES.get(
        normalized_decision,
    )



    if normalized_decision_value is None:
        raise ValidationError(
            "decision must be a valid approval decision.",
        )



    return normalized_decision_value




# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------



def _apply_tenant_filter(
    query,
    tenant_id: str | None,
):
    """Apply tenant isolation when a tenant identifier is supplied."""
    if not tenant_id:
        return query



    normalized_tenant_id = str(tenant_id).strip()



    if not normalized_tenant_id:
        return query



    return query.where(
        ApprovalRequestModel.tenant_id == normalized_tenant_id,
    )




# ---------------------------------------------------------------------------
# Create operations
# ---------------------------------------------------------------------------



async def create_approval_request(
    db: AsyncSession,
    *,
    workflow_id: str | UUID,
    workflow_step: str,
    requested_by: str | None = None,
    tenant_id: str | None = None,
    approver_role: str | None = None,
    approver_user_id: str | None = None,
    payload: dict[str, Any] | None = None,
    expires_at: datetime | None = None,
) -> ApprovalRequestModel:
    """Create and persist a new approval request."""
    normalized_workflow_id = _normalize_workflow_id(workflow_id)



    if normalized_workflow_id is None:
        raise ValidationError(
            "workflow_id is required.",
        )



    normalized_workflow_step = _normalize_bounded_text(
        workflow_step,
    )



    if normalized_workflow_step is None:
        raise ValidationError(
            "workflow_step is required.",
        )



    if expires_at is not None and expires_at <= _utc_now():
        raise ValidationError(
            "Approval expiration must be in the future.",
        )



    approval = ApprovalRequestModel(
        workflow_id=normalized_workflow_id,
        workflow_step=normalized_workflow_step,
        requested_by=requested_by,
        tenant_id=tenant_id,
        approver_role=approver_role,
        approver_user_id=approver_user_id,
        payload=payload or {},
        status=ApprovalStatus.PENDING.value,
        expires_at=expires_at,
    )



    approval = await create_record(
        db,
        approval,
    )



    bind_workflow_context(
        str(normalized_workflow_id),
    )



    logger.info(
        "approval_request_created",
        approval_id=str(approval.id),
        workflow_id=str(normalized_workflow_id),
        workflow_step=approval.workflow_step,
        tenant_id=tenant_id,
        approver_role=approver_role,
        expires_at=expires_at.isoformat() if expires_at else None,
    )



    return approval




# ---------------------------------------------------------------------------
# Retrieval operations
# ---------------------------------------------------------------------------



async def get_approval_request(
    db: AsyncSession,
    approval_id: str | UUID,
    *,
    tenant_id: str | None = None,
) -> ApprovalRequestModel | None:
    """Retrieve an approval request by ID."""
    normalized_approval_id = _normalize_approval_id(
        approval_id,
    )



    query = select(ApprovalRequestModel).where(
        ApprovalRequestModel.id == normalized_approval_id,
    )



    query = _apply_tenant_filter(
        query,
        tenant_id,
    )



    result = await db.execute(
        query,
    )



    return result.scalar_one_or_none()




async def get_approval_request_or_404(
    db: AsyncSession,
    approval_id: str | UUID,
    *,
    tenant_id: str | None = None,
) -> ApprovalRequestModel:
    """Retrieve an approval request by ID or raise `NotFoundError`."""
    approval = await get_approval_request(
        db,
        approval_id,
        tenant_id=tenant_id,
    )



    if approval is None:
        raise NotFoundError(
            "Approval request was not found.",
            details={
                "approval_id": str(approval_id),
            },
        )



    return approval




async def get_pending_approval_for_workflow(
    db: AsyncSession,
    workflow_id: str | UUID,
    *,
    workflow_step: str | None = None,
    tenant_id: str | None = None,
) -> ApprovalRequestModel | None:
    """Retrieve the active pending approval for a workflow."""
    normalized_workflow_id = _normalize_workflow_id(
        workflow_id,
    )



    if normalized_workflow_id is None:
        raise ValidationError(
            "workflow_id is required.",
        )



    query = select(ApprovalRequestModel).where(
        and_(
            ApprovalRequestModel.workflow_id == normalized_workflow_id,
            ApprovalRequestModel.status == ApprovalStatus.PENDING.value,
        ),
    )



    normalized_workflow_step = _normalize_bounded_text(
        workflow_step,
    )



    if normalized_workflow_step:
        query = query.where(
            ApprovalRequestModel.workflow_step == normalized_workflow_step,
        )



    query = _apply_tenant_filter(
        query,
        tenant_id,
    )



    query = query.order_by(
        ApprovalRequestModel.created_at.desc(),
    ).limit(
        1,
    )



    result = await db.execute(
        query,
    )



    return result.scalar_one_or_none()




# ---------------------------------------------------------------------------
# Listing and counting operations
# ---------------------------------------------------------------------------



async def list_approval_requests(
    db: AsyncSession,
    *,
    pagination: PaginationParams,
    tenant_id: str | None = None,
    workflow_id: str | UUID | None = None,
    status: str | ApprovalStatus | None = None,
    workflow_step: str | None = None,
    approver_user_id: str | None = None,
    approver_role: str | None = None,
    created_after: datetime | None = None,
    created_before: datetime | None = None,
) -> Page[ApprovalRequestModel]:
    """Retrieve a paginated, filtered list of approval requests."""
    normalized_workflow_id = _normalize_workflow_id(
        workflow_id,
    )



    normalized_status = _normalize_status(
        status,
    )



    normalized_workflow_step = _normalize_bounded_text(
        workflow_step,
    )



    filters = []



    if tenant_id:
        filters.append(
            ApprovalRequestModel.tenant_id == tenant_id,
        )



    if normalized_workflow_id is not None:
        filters.append(
            ApprovalRequestModel.workflow_id == normalized_workflow_id,
        )



    if normalized_status is not None:
        filters.append(
            ApprovalRequestModel.status == normalized_status.value,
        )



    if normalized_workflow_step:
        filters.append(
            ApprovalRequestModel.workflow_step == normalized_workflow_step,
        )



    if approver_user_id:
        filters.append(
            ApprovalRequestModel.approver_user_id == approver_user_id,
        )



    if approver_role:
        filters.append(
            ApprovalRequestModel.approver_role == approver_role,
        )



    if created_after is not None:
        filters.append(
            ApprovalRequestModel.created_at >= created_after,
        )



    if created_before is not None:
        filters.append(
            ApprovalRequestModel.created_at <= created_before,
        )



    count_query = select(
        func.count(),
    ).select_from(
        ApprovalRequestModel,
    )



    if filters:
        count_query = count_query.where(
            and_(*filters),
        )



    count_result = await db.execute(
        count_query,
    )



    total = int(
        count_result.scalar_one(),
    )



    query = select(ApprovalRequestModel).order_by(
        ApprovalRequestModel.created_at.desc(),
        ApprovalRequestModel.id.desc(),
    )



    if filters:
        query = query.where(
            and_(*filters),
        )



    result = await db.execute(
        query.offset(
            pagination.skip,
        ).limit(
            pagination.limit,
        ),
    )



    approvals = list(
        result.scalars().all(),
    )



    return Page[ApprovalRequestModel].create(
        items=approvals,
        total=total,
        skip=pagination.skip,
        limit=pagination.limit,
    )




async def count_approval_requests(
    db: AsyncSession,
    *,
    tenant_id: str | None = None,
    status: str | ApprovalStatus | None = None,
) -> int:
    """Count approval requests matching optional filters."""
    normalized_status = _normalize_status(
        status,
    )



    filters = []



    if tenant_id:
        filters.append(
            ApprovalRequestModel.tenant_id == tenant_id,
        )



    if normalized_status is not None:
        filters.append(
            ApprovalRequestModel.status == normalized_status.value,
        )



    query = select(
        func.count(),
    ).select_from(
        ApprovalRequestModel,
    )



    if filters:
        query = query.where(
            and_(*filters),
        )



    result = await db.execute(
        query,
    )



    return int(
        result.scalar_one(),
    )




# ---------------------------------------------------------------------------
# Decision operations
# ---------------------------------------------------------------------------



async def _ensure_decision_allowed(
    db: AsyncSession,
    approval: ApprovalRequestModel,
) -> ApprovalStatus:
    """Ensure an approval request can still receive a decision."""
    current_status = _normalize_status(
        approval.status,
    )



    if current_status is None:
        raise ValidationError(
            "Approval request status is invalid.",
        )



    if current_status is not ApprovalStatus.PENDING:
        raise ConflictError(
            "Approval request has already been decided.",
            details={
                "current_status": current_status.value,
            },
        )



    if approval.expires_at is not None and approval.expires_at <= _utc_now():
        approval.status = ApprovalStatus.EXPIRED.value
        approval.decision = ApprovalDecision.REQUEST_CHANGES.value
        approval.decided_at = _utc_now()
        approval.updated_at = _utc_now()



        approval = await update_record(
            db,
            approval,
        )



        logger.warning(
            "approval_request_expired_during_decision",
            approval_id=str(approval.id),
            workflow_id=str(approval.workflow_id),
        )



        raise WorkflowStateError(
            "Approval request has expired.",
            details={
                "approval_id": str(approval.id),
            },
        )



    return current_status




async def _apply_decision(
    db: AsyncSession,
    approval: ApprovalRequestModel,
    *,
    status: ApprovalStatus,
    decision: ApprovalDecision,
    decided_by: str,
    comment: str | None,
) -> ApprovalRequestModel:
    """Apply and persist an approval decision."""
    approval.status = status.value
    approval.decision = decision.value
    approval.decided_by = decided_by
    approval.decision_comment = _normalize_bounded_text(
        comment,
    )
    approval.decided_at = _utc_now()
    approval.updated_at = _utc_now()



    approval = await update_record(
        db,
        approval,
    )



    bind_workflow_context(
        str(approval.workflow_id),
    )



    return approval




async def approve_approval_request(
    db: AsyncSession,
    approval_id: str | UUID,
    *,
    decided_by: str,
    comment: str | None = None,
    tenant_id: str | None = None,
) -> ApprovalRequestModel:
    """Approve a pending approval request."""
    normalized_decided_by = _normalize_bounded_text(
        decided_by,
    )



    if normalized_decided_by is None:
        raise ValidationError(
            "decided_by is required.",
        )



    approval = await get_approval_request_or_404(
        db,
        approval_id,
        tenant_id=tenant_id,
    )



    await _ensure_decision_allowed(
        db,
        approval,
    )



    approval = await _apply_decision(
        db,
        approval,
        status=ApprovalStatus.APPROVED,
        decision=ApprovalDecision.APPROVED,
        decided_by=normalized_decided_by,
        comment=comment,
    )



    logger.info(
        "approval_request_approved",
        approval_id=str(approval.id),
        workflow_id=str(approval.workflow_id),
        decided_by=normalized_decided_by,
    )



    return approval




async def reject_approval_request(
    db: AsyncSession,
    approval_id: str | UUID,
    *,
    decided_by: str,
    comment: str | None = None,
    tenant_id: str | None = None,
) -> ApprovalRequestModel:
    """Reject a pending approval request."""
    normalized_decided_by = _normalize_bounded_text(
        decided_by,
    )



    if normalized_decided_by is None:
        raise ValidationError(
            "decided_by is required.",
        )



    approval = await get_approval_request_or_404(
        db,
        approval_id,
        tenant_id=tenant_id,
    )



    await _ensure_decision_allowed(
        db,
        approval,
    )



    approval = await _apply_decision(
        db,
        approval,
        status=ApprovalStatus.REJECTED,
        decision=ApprovalDecision.REJECTED,
        decided_by=normalized_decided_by,
        comment=comment,
    )



    logger.warning(
        "approval_request_rejected",
        approval_id=str(approval.id),
        workflow_id=str(approval.workflow_id),
        decided_by=normalized_decided_by,
    )



    return approval




async def request_changes(
    db: AsyncSession,
    approval_id: str | UUID,
    *,
    decided_by: str,
    comment: str | None = None,
    tenant_id: str | None = None,
) -> ApprovalRequestModel:
    """Request changes on a pending approval request."""
    normalized_decided_by = _normalize_bounded_text(
        decided_by,
    )



    if normalized_decided_by is None:
        raise ValidationError(
            "decided_by is required.",
        )



    approval = await get_approval_request_or_404(
        db,
        approval_id,
        tenant_id=tenant_id,
    )



    await _ensure_decision_allowed(
        db,
        approval,
    )



    approval = await _apply_decision(
        db,
        approval,
        status=ApprovalStatus.REJECTED,
        decision=ApprovalDecision.REQUEST_CHANGES,
        decided_by=normalized_decided_by,
        comment=comment,
    )



    logger.info(
        "approval_changes_requested",
        approval_id=str(approval.id),
        workflow_id=str(approval.workflow_id),
        decided_by=normalized_decided_by,
    )



    return approval




async def cancel_approval_request(
    db: AsyncSession,
    approval_id: str | UUID,
    *,
    cancelled_by: str | None = None,
    reason: str | None = None,
    tenant_id: str | None = None,
) -> ApprovalRequestModel:
    """Cancel a pending approval request."""
    approval = await get_approval_request_or_404(
        db,
        approval_id,
        tenant_id=tenant_id,
    )



    current_status = _normalize_status(
        approval.status,
    )



    if current_status is None:
        raise ValidationError(
            "Approval request status is invalid.",
        )



    if current_status is not ApprovalStatus.PENDING:
        raise ConflictError(
            "Only pending approval requests can be cancelled.",
            details={
                "current_status": current_status.value,
            },
        )



    approval.status = ApprovalStatus.CANCELLED.value
    approval.decision = ApprovalDecision.REQUEST_CHANGES.value
    approval.decided_by = _normalize_bounded_text(
        cancelled_by,
    )
    approval.decision_comment = _normalize_bounded_text(
        reason,
    )
    approval.decided_at = _utc_now()
    approval.updated_at = _utc_now()



    approval = await update_record(
        db,
        approval,
    )



    bind_workflow_context(
        str(approval.workflow_id),
    )



    logger.info(
        "approval_request_cancelled",
        approval_id=str(approval.id),
        workflow_id=str(approval.workflow_id),
        cancelled_by=cancelled_by,
    )


    return approval

# ---------------------------------------------------------------------------
# Expiration operations
# ---------------------------------------------------------------------------


async def expire_stale_approvals(
    db: AsyncSession,
    *,
    now: datetime | None = None,
    tenant_id: str | None = None,
    limit: int = 100,
) -> Sequence[ApprovalRequestModel]:
    """Expire pending approval requests whose expiration time has passed."""
    current_time = _utc_now() if now is None else now



    query = select(ApprovalRequestModel).where(
        and_(
            ApprovalRequestModel.status == ApprovalStatus.PENDING.value,
            ApprovalRequestModel.expires_at.is_not(None),
            ApprovalRequestModel.expires_at <= current_time,
        ),
    )


    query = _apply_tenant_filter(
        query,
        tenant_id,
    )


    query = query.order_by(
        ApprovalRequestModel.expires_at.asc(),
    ).limit(
        max(
            1,
            limit,
        ),
    )



    result = await db.execute(
        query,
    )

    approvals = list(
        result.scalars().all(),
    )


    expired_approvals: list[ApprovalRequestModel] = []



    for approval in approvals:
        approval.status = ApprovalStatus.EXPIRED.value
        approval.decision = ApprovalDecision.REQUEST_CHANGES.value
        approval.decided_at = current_time
        approval.updated_at = current_time



        expired_approval = await update_record(
            db,
            approval,
        )



        expired_approvals.append(
            expired_approval,
        )



    if expired_approvals:
        logger.warning(
            "approval_requests_expired",
            expired_count=len(expired_approvals),
            tenant_id=tenant_id,
        )

    return expired_approvals