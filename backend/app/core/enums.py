"""Shared application enums.




Use these enums for workflow states, ingestion lifecycle, document types,
provider identifiers, approval decisions, interrupt types, recovery actions,
and API error categories.




Design rules:
- Use StrEnum for string-valued enums.
- Preserve member names and values: callers and persisted data may depend
  on them.
- Keep behavior broadly useful, deterministic, and side-effect free.
- Never store secrets, credentials, provider payloads, or customer content
  as enum values.




Lifecycle semantics:
- A terminal classification identifies a final outcome for the current
  processing attempt or lifecycle phase.
- It does not enforce a transition graph or prohibit an explicit retry,
  restoration, or reprocessing operation.
- Retry eligibility depends on application policy, authorization, retry
  budgets, idempotency, and the underlying failure.
- Enum properties describe status categories; services enforce transitions.




Provider enums identify recognized provider names. Membership alone does
not establish that a provider adapter is configured or implemented.
"""




from __future__ import annotations




from enum import StrEnum, unique




@unique
class Environment(StrEnum):
    """Deployment environments."""


    LOCAL = "local"
    DEVELOPMENT = "development"
    TEST = "test"
    STAGING = "staging"
    PRODUCTION = "production"


    @property
    def is_production(self) -> bool:
        """Whether the environment is production."""
        return self is Environment.PRODUCTION


    @property
    def is_development(self) -> bool:
        """Whether the environment is local or development."""
        return self in (Environment.LOCAL, Environment.DEVELOPMENT)


    @property
    def is_test(self) -> bool:
        """Whether the environment is used for automated tests."""
        return self is Environment.TEST


    @property
    def requires_strict_security(self) -> bool:
        """Whether the environment requires production-grade safeguards."""
        return self in (Environment.STAGING, Environment.PRODUCTION)




@unique
class JobStatus(StrEnum):
    """Lifecycle status for asynchronous ingestion and processing jobs."""


    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


    @property
    def is_terminal(self) -> bool:
        """Whether the current processing attempt has reached an outcome."""
        return self in type(self).terminal_statuses()


    @property
    def is_successful(self) -> bool:
        """Whether the job completed fully or partially."""
        return self in (JobStatus.COMPLETED, JobStatus.PARTIALLY_COMPLETED)


    @property
    def is_retryable(self) -> bool:
        """Whether the status is a candidate for retry."""
        return self in type(self).retryable_statuses()


    @property
    def is_active(self) -> bool:
        """Whether the job is queued or processing."""
        return self in type(self).active_statuses()


    @classmethod
    def active_statuses(cls) -> tuple["JobStatus", ...]:
        """Return statuses representing work still in progress."""
        return (cls.QUEUED, cls.PROCESSING)


    @classmethod
    def terminal_statuses(cls) -> tuple["JobStatus", ...]:
        """Return final outcomes for a processing attempt."""
        return (
            cls.COMPLETED,
            cls.PARTIALLY_COMPLETED,
            cls.FAILED,
            cls.CANCELLED,
            cls.TIMED_OUT,
        )


    @classmethod
    def retryable_statuses(cls) -> tuple["JobStatus", ...]:
        """Return statuses that are candidates for policy-controlled retry."""
        return (cls.FAILED, cls.TIMED_OUT)




@unique
class IngestionJobStatus(StrEnum):
    """Lifecycle status for an ingestion job."""


    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


    @property
    def is_terminal(self) -> bool:
        """Whether the ingestion job has reached a final outcome."""
        return self in type(self).terminal_statuses()


    @property
    def is_successful(self) -> bool:
        """Whether the ingestion job completed fully or partially."""
        return self in (
            IngestionJobStatus.COMPLETED,
            IngestionJobStatus.PARTIALLY_COMPLETED,
        )


    @property
    def is_retryable(self) -> bool:
        """Whether the ingestion job is a candidate for retry."""
        return self in (
            IngestionJobStatus.FAILED,
            IngestionJobStatus.TIMED_OUT,
        )


    @property
    def is_active(self) -> bool:
        """Whether the ingestion job is queued or processing."""
        return self in type(self).active_statuses()


    @classmethod
    def active_statuses(cls) -> tuple["IngestionJobStatus", ...]:
        """Return ingestion-job statuses representing work in progress."""
        return (cls.QUEUED, cls.PROCESSING)


    @classmethod
    def terminal_statuses(cls) -> tuple["IngestionJobStatus", ...]:
        """Return final outcomes for an ingestion-job attempt."""
        return (
            cls.COMPLETED,
            cls.PARTIALLY_COMPLETED,
            cls.FAILED,
            cls.CANCELLED,
            cls.TIMED_OUT,
        )




@unique
class WorkflowStep(StrEnum):
    """Workflow stages and control/outcome markers."""


    INITIALIZED = "initialized"
    INTAKE = "intake"
    INGESTION = "ingestion"
    RETRIEVAL = "retrieval"
    REQUIREMENTS = "requirements"
    DESIGN = "design"
    CODE_GENERATION = "code_generation"
    VALIDATION = "validation"
    REVIEW = "review"
    PUBLISHING = "publishing"
    PAUSED = "paused"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    ERROR = "error"


    @classmethod
    def ordered_steps(cls) -> tuple["WorkflowStep", ...]:
        """Return the normal forward execution order."""
        return (
            cls.INITIALIZED,
            cls.INTAKE,
            cls.INGESTION,
            cls.RETRIEVAL,
            cls.REQUIREMENTS,
            cls.DESIGN,
            cls.CODE_GENERATION,
            cls.VALIDATION,
            cls.REVIEW,
            cls.PUBLISHING,
            cls.COMPLETED,
        )


    @classmethod
    def retryable_steps(cls) -> tuple["WorkflowStep", ...]:
        """Return stages eligible for a policy-controlled retry."""
        return (
            cls.RETRIEVAL,
            cls.INGESTION,
            cls.REQUIREMENTS,
            cls.DESIGN,
            cls.CODE_GENERATION,
            cls.VALIDATION,
        )


    @property
    def is_terminal(self) -> bool:
        """Whether the current workflow attempt has reached an outcome."""
        return self in (
            WorkflowStep.COMPLETED,
            WorkflowStep.ERROR,
            WorkflowStep.CANCELLED,
        )


    @property
    def is_failed(self) -> bool:
        """Whether the workflow entered an error state."""
        return self is WorkflowStep.ERROR


    @property
    def is_cancelled(self) -> bool:
        """Whether the workflow was cancelled."""
        return self is WorkflowStep.CANCELLED


    @property
    def is_paused(self) -> bool:
        """Whether the workflow is paused."""
        return self is WorkflowStep.PAUSED


    @property
    def requires_human_review(self) -> bool:
        """Whether this step normally requires human review."""
        return self is WorkflowStep.REVIEW




@unique
class WorkflowControlAction(StrEnum):
    """Operator or user actions that affect workflow execution."""


    START = "start"
    PAUSE = "pause"
    RESUME = "resume"
    CANCEL = "cancel"
    RETRY = "retry"
    APPROVE = "approve"
    REQUEST_CHANGES = "request_changes"
    REJECT = "reject"




@unique
class WorkflowTrigger(StrEnum):
    """How a workflow execution was started."""


    API = "api"
    MANUAL = "manual"
    SCHEDULED = "scheduled"
    WEBHOOK = "webhook"
    INTEGRATION = "integration"
    MCP = "mcp"
    RETRY = "retry"
    SYSTEM = "system"




@unique
class DocumentStatus(StrEnum):
    """Lifecycle status for a source document."""


    UPLOADED = "uploaded"
    UPLOADING = "uploading"
    PROCESSING = "processing"
    PROCESSED = "processed"
    INDEXED = "indexed"
    READY = "ready"
    FAILED = "failed"
    ARCHIVED = "archived"
    DELETED = "deleted"


    @property
    def is_terminal(self) -> bool:
        """Whether the document is outside active processing."""
        return self in (
            DocumentStatus.PROCESSED,
            DocumentStatus.INDEXED,
            DocumentStatus.READY,
            DocumentStatus.FAILED,
            DocumentStatus.ARCHIVED,
            DocumentStatus.DELETED,
        )


    @property
    def is_active(self) -> bool:
        """Whether the document is awaiting or undergoing processing."""
        return self in (
            DocumentStatus.UPLOADED,
            DocumentStatus.UPLOADING,
            DocumentStatus.PROCESSING,
        )




@unique
class DocumentType(StrEnum):
    """Supported logical document categories."""


    REQUIREMENTS = "requirements"
    ARCHITECTURE = "architecture"
    DESIGN = "design"
    TEST_PLAN = "test_plan"
    SPECIFICATION = "specification"
    CODE = "code"
    KNOWLEDGE_BASE = "knowledge_base"
    POLICY = "policy"
    CONTRACT = "contract"
    INVOICE = "invoice"
    REPORT = "report"
    OTHER = "other"




@unique
class IngestionSourceType(StrEnum):
    """Origin of ingested content."""


    UPLOAD = "upload"
    URL = "url"
    FIGMA = "figma"
    WORDPRESS = "wordpress"
    CMS = "cms"
    GOOGLE_DRIVE = "google_drive"
    SHAREPOINT = "sharepoint"
    S3 = "s3"
    API = "api"
    WORKFLOW = "workflow"




@unique
class IngestionItemStatus(StrEnum):
    """Status of an individual item in an ingestion job."""


    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"




@unique
class EmbeddingStatus(StrEnum):
    """Lifecycle status for vector embedding generation."""


    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    STALE = "stale"


    @property
    def is_searchable(self) -> bool:
        """Whether the embedding status qualifies it for retrieval."""
        return self is EmbeddingStatus.READY




@unique
class RetrievalMode(StrEnum):
    """Supported retrieval strategies."""


    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"




@unique
class RetrievalPurpose(StrEnum):
    """Purpose of a retrieval request."""


    DESIGN_CONTEXT = "design_context"
    DOMAIN_KNOWLEDGE = "domain_knowledge"
    DOCUMENT_CITATIONS = "document_citations"
    CMS_CONTENT = "cms_content"
    WORKFLOW_CONTEXT = "workflow_context"




@unique
class RelevanceLabel(StrEnum):
    """Human relevance label for retrieval feedback."""


    HIGHLY_RELEVANT = "highly_relevant"
    RELEVANT = "relevant"
    PARTIALLY_RELEVANT = "partially_relevant"
    NOT_RELEVANT = "not_relevant"




@unique
class LLMProvider(StrEnum):
    """Recognized large-language-model provider identifiers."""


    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    AZURE_OPENAI = "azure_openai"
    GOOGLE = "google"
    BEDROCK = "bedrock"
    OLLAMA = "ollama"




@unique
class EmbeddingProvider(StrEnum):
    """Recognized embedding provider identifiers."""


    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"
    GOOGLE = "google"
    BEDROCK = "bedrock"
    LOCAL = "local"




@unique
class ExternalIntegrationProvider(StrEnum):
    """Recognized external integration provider identifiers."""


    FIGMA = "figma"
    WORDPRESS = "wordpress"
    GITHUB = "github"
    GOOGLE_DRIVE = "google_drive"
    SHAREPOINT = "sharepoint"
    S3 = "s3"
    SLACK = "slack"
    SALESFORCE = "salesforce"
    CUSTOM = "custom"




@unique
class ApprovalStatus(StrEnum):
    """Lifecycle status for an approval request."""


    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    CHANGES_REQUESTED = "changes_requested"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


    @property
    def is_pending(self) -> bool:
        """Whether the approval request is awaiting a decision."""
        return self is ApprovalStatus.PENDING


    @property
    def is_decided(self) -> bool:
        """Whether the approval request has received a decision."""
        return self in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED)


    @property
    def allows_publication(self) -> bool:
        """Whether this status permits publication."""
        return self is ApprovalStatus.APPROVED


    @property
    def is_terminal(self) -> bool:
        """Whether the approval request has reached a final outcome."""
        return self in (
            ApprovalStatus.APPROVED,
            ApprovalStatus.REJECTED,
            ApprovalStatus.CANCELLED,
            ApprovalStatus.EXPIRED,
        )




@unique
class ApprovalDecision(StrEnum):
    """Decision made by a reviewer or approver."""


    APPROVED = "approve"
    REQUEST_CHANGES = "request_changes"
    REJECTED = "reject"


    @property
    def allows_publication(self) -> bool:
        """Whether this decision permits publication."""
        return self is ApprovalDecision.APPROVED


    @property
    def is_recoverable(self) -> bool:
        """Whether the decision permits another workflow attempt."""
        return self is ApprovalDecision.REQUEST_CHANGES




@unique
class ReviewStatus(StrEnum):
    """Lifecycle status for a human review."""


    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    CHANGES_REQUESTED = "changes_requested"


    @property
    def is_pending(self) -> bool:
        """Whether the review is awaiting a decision."""
        return self is ReviewStatus.PENDING_APPROVAL


    @property
    def is_decided(self) -> bool:
        """Whether the review has received a decision."""
        return self in (ReviewStatus.APPROVED, ReviewStatus.REJECTED)


    @property
    def allows_publication(self) -> bool:
        """Whether this review status permits publication."""
        return self is ReviewStatus.APPROVED




@unique
class ValidationOutcome(StrEnum):
    """Outcome of automated validation."""


    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


    @property
    def allows_review(self) -> bool:
        """Whether this outcome may proceed to human review."""
        return True


    @property
    def blocks_publication(self) -> bool:
        """Whether this outcome blocks publication."""
        return self is ValidationOutcome.FAILED




@unique
class QualityGateStatus(StrEnum):
    """Outcome of a quality gate check."""


    NOT_RUN = "not_run"
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


    @property
    def blocks_publication(self) -> bool:
        """Whether this quality-gate outcome blocks publication."""
        return self in (QualityGateStatus.NOT_RUN, QualityGateStatus.FAILED)




@unique
class ApprovalPriority(StrEnum):
    """Priority assigned to an approval request."""


    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"




@unique
class ArtifactType(StrEnum):
    """Types of generated or uploaded artifacts."""


    DESIGN = "design"
    CODE = "code"
    DOCUMENT = "document"
    IMAGE = "image"
    VIDEO = "video"
    DATA = "data"
    REPORT = "report"
    OTHER = "other"




@unique
class ArtifactStatus(StrEnum):
    """Lifecycle status for an artifact."""


    DRAFT = "draft"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    ARCHIVED = "archived"
    DELETED = "deleted"




@unique
class NotificationStatus(StrEnum):
    """Lifecycle status for an in-app notification."""


    UNREAD = "unread"
    READ = "read"
    ARCHIVED = "archived"




@unique
class NotificationChannel(StrEnum):
    """Recognized notification delivery channels."""


    EMAIL = "email"
    IN_APP = "in_app"
    WEBHOOK = "webhook"
    PUSH = "push"
    SMS = "sms"




@unique
class NotificationDeliveryStatus(StrEnum):
    """Lifecycle status for a notification delivery attempt."""


    PENDING = "pending"
    PROCESSING = "processing"
    DELIVERED = "delivered"
    FAILED = "failed"
    CANCELLED = "cancelled"


    @property
    def is_terminal(self) -> bool:
        """Whether the delivery attempt has reached an outcome."""
        return self in (
            NotificationDeliveryStatus.DELIVERED,
            NotificationDeliveryStatus.FAILED,
            NotificationDeliveryStatus.CANCELLED,
        )




@unique
class IntegrationStatus(StrEnum):
    """Lifecycle status for an external integration."""


    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    ERROR = "error"
    EXPIRED = "expired"
    DISABLED = "disabled"




@unique
class IntegrationAuthType(StrEnum):
    """Recognized integration authentication mechanisms."""


    API_KEY = "api_key"
    OAUTH2 = "oauth2"
    BASIC = "basic"
    BEARER = "bearer"
    SERVICE_ACCOUNT = "service_account"
    NONE = "none"




@unique
class SyncStatus(StrEnum):
    """Lifecycle status for integration synchronization."""


    IDLE = "idle"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"




@unique
class SyncType(StrEnum):
    """Type of synchronization operation."""


    FULL = "full"
    INCREMENTAL = "incremental"
    RECONCILIATION = "reconciliation"




@unique
class WebhookEventStatus(StrEnum):
    """Lifecycle status for an inbound webhook event."""


    RECEIVED = "received"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"
    DEAD_LETTERED = "dead_lettered"
    IGNORED = "ignored"


    @property
    def is_terminal(self) -> bool:
        """Whether event processing has reached an outcome."""
        return self in (
            WebhookEventStatus.PROCESSED,
            WebhookEventStatus.FAILED,
            WebhookEventStatus.DEAD_LETTERED,
            WebhookEventStatus.IGNORED,
        )




@unique
class WebhookDeliveryStatus(StrEnum):
    """Lifecycle status for an outbound webhook delivery."""


    PENDING = "pending"
    PROCESSING = "processing"
    DELIVERED = "delivered"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DEAD_LETTERED = "dead_lettered"


    @property
    def is_terminal(self) -> bool:
        """Whether the delivery attempt has reached an outcome."""
        return self in (
            WebhookDeliveryStatus.DELIVERED,
            WebhookDeliveryStatus.FAILED,
            WebhookDeliveryStatus.CANCELLED,
        )




@unique
class WebhookSignatureAlgorithm(StrEnum):
    """Recognized webhook signature algorithms."""


    HMAC_SHA256 = "hmac-sha256"
    HMAC_SHA512 = "hmac-sha512"




@unique
class UsageType(StrEnum):
    """Metered usage categories."""


    LLM_TOKENS = "llm_tokens"
    EMBEDDING_TOKENS = "embedding_tokens"
    API_CALLS = "api_calls"
    DOCUMENTS = "documents"
    STORAGE_BYTES = "storage_bytes"
    WORKFLOW_EXECUTIONS = "workflow_executions"




@unique
class RetentionAction(StrEnum):
    """Action taken when a retention period expires."""


    DELETE = "delete"
    ARCHIVE = "archive"
    ANONYMIZE = "anonymize"




@unique
class RetentionJobStatus(StrEnum):
    """Lifecycle status for a retention sweep."""


    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


    @property
    def is_terminal(self) -> bool:
        """Whether the retention sweep attempt has reached an outcome."""
        return self in (
            RetentionJobStatus.COMPLETED,
            RetentionJobStatus.FAILED,
            RetentionJobStatus.CANCELLED,
        )




@unique
class UserRole(StrEnum):
    """Tenant-scoped user roles."""


    OWNER = "owner"
    ADMIN = "admin"
    DEVELOPER = "developer"
    REVIEWER = "reviewer"
    EDITOR = "editor"
    MEMBER = "member"
    VIEWER = "viewer"


    @property
    def can_approve_workflows(self) -> bool:
        """Whether this role may approve workflow publication."""
        return self in (UserRole.ADMIN, UserRole.REVIEWER)


    @property
    def can_manage_documents(self) -> bool:
        """Whether this role may create or modify documents."""
        return self in (UserRole.ADMIN, UserRole.DEVELOPER)


    @property
    def can_start_workflows(self) -> bool:
        """Whether this role may start generation workflows."""
        return self in (UserRole.ADMIN, UserRole.DEVELOPER)




@unique
class UserStatus(StrEnum):
    """Lifecycle status for a user account."""


    ACTIVE = "active"
    INVITED = "invited"
    SUSPENDED = "suspended"
    DEACTIVATED = "deactivated"
    DELETED = "deleted"




@unique
class TenantStatus(StrEnum):
    """Lifecycle status for a tenant workspace."""


    ACTIVE = "active"
    SUSPENDED = "suspended"
    DELETED = "deleted"




@unique
class TenantPlan(StrEnum):
    """Tenant subscription plans."""


    TRIAL = "trial"
    STANDARD = "standard"
    PROFESSIONAL = "professional"
    ENTERPRISE = "enterprise"




@unique
class InvitationStatus(StrEnum):
    """Lifecycle status for a tenant invitation."""


    PENDING = "pending"
    ACCEPTED = "accepted"
    REVOKED = "revoked"
    EXPIRED = "expired"




@unique
class InterruptType(StrEnum):
    """Types of workflow interruptions."""


    APPROVAL_REQUIRED = "approval_required"
    HUMAN_REVIEW = "human_review"
    HUMAN_APPROVAL = "human_approval"
    VALIDATION_FAILURE = "validation_failure"
    PROVIDER_FAILURE = "provider_failure"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    MANUAL_PAUSE = "manual_pause"
    SYSTEM_ERROR = "system_error"


    @property
    def requires_approval(self) -> bool:
        """Whether this interruption requires an approval decision."""
        return self is InterruptType.APPROVAL_REQUIRED




@unique
class InterruptStatus(StrEnum):
    """Lifecycle status for a workflow interruption."""


    PENDING_REVIEW = "pending_review"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


    @property
    def is_pending(self) -> bool:
        """Whether the interruption is awaiting review or resolution."""
        return self is InterruptStatus.PENDING_REVIEW


    @property
    def is_terminal(self) -> bool:
        """Whether the interruption has reached a final outcome."""
        return self in type(self).terminal_statuses()


    @classmethod
    def terminal_statuses(cls) -> tuple["InterruptStatus", ...]:
        """Return final outcomes for an interruption."""
        return (cls.RESOLVED, cls.CANCELLED, cls.EXPIRED)




@unique
class RecoveryAction(StrEnum):
    """Recovery action identifiers for interrupted workflows."""


    RESUME = "resume"
    RETRY = "retry"
    ROLLBACK = "rollback"
    SKIP = "skip"
    CANCEL = "cancel"
    FAIL = "fail"
    ESCALATE = "escalate"
    HUMAN_REVIEW = "human_review"


    @property
    def is_automated(self) -> bool:
        """Whether this recovery action can be performed automatically."""
        return self is RecoveryAction.RETRY


    @property
    def requires_human(self) -> bool:
        """Whether this recovery action requires human involvement."""
        return self is RecoveryAction.HUMAN_REVIEW


@unique
class AuditEventType(StrEnum):
    """High-level audit event categories."""


    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    DOCUMENT = "document"
    WORKFLOW = "workflow"
    APPROVAL = "approval"
    ARTIFACT = "artifact"
    INTEGRATION = "integration"
    WEBHOOK = "webhook"
    NOTIFICATION = "notification"
    USAGE = "usage"
    RETENTION = "retention"
    ADMINISTRATION = "administration"


@unique
class AuditOutcome(StrEnum):
    """Outcome of an audited action."""


    SUCCESS = "success"
    FAILURE = "failure"
    DENIED = "denied"
    SKIPPED = "skipped"

@unique
class TelemetryEvent(StrEnum):
    """Structured telemetry event names."""


    WORKFLOW_STARTED = "workflow_started"
    WORKFLOW_COMPLETED = "workflow_completed"
    WORKFLOW_FAILED = "workflow_failed"
    WORKFLOW_CANCELLED = "workflow_cancelled"
    WORKFLOW_RETRY_SCHEDULED = "workflow_retry_scheduled"
    PROVIDER_USAGE = "workflow_provider_usage"
    HUMAN_REVIEW_REQUESTED = "workflow_human_review_requested"
    HUMAN_REVIEW_RESOLVED = "workflow_human_review_resolved"

@unique
class ApiErrorCode(StrEnum):
    """Stable machine-readable API error codes."""


    INTERNAL_ERROR = "internal_error"
    VALIDATION_ERROR = "validation_error"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    AUTHENTICATION_ERROR = "authentication_error"
    AUTHORIZATION_ERROR = "authorization_error"
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
    EXTERNAL_PROVIDER_ERROR = "external_provider_error"
    DATABASE_UNAVAILABLE = "database_unavailable"
    SERVICE_UNAVAILABLE = "service_unavailable"


@unique
class ErrorCode(StrEnum):
    """Stable machine-readable application error codes."""


    INTERNAL_ERROR = "internal_error"
    VALIDATION_ERROR = "validation_error"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    AUTHENTICATION_ERROR = "authentication_error"
    AUTHORIZATION_ERROR = "authorization_error"
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
    PROVIDER_TIMEOUT = "provider_timeout"
    EXTERNAL_PROVIDER_ERROR = "external_provider_error"
    DATABASE_ERROR = "database_error"
    DATABASE_INTEGRITY_ERROR = "database_integrity_error"
    DATABASE_UNAVAILABLE = "database_unavailable"
    WORKFLOW_ERROR = "workflow_error"
    INGESTION_ERROR = "ingestion_error"
    EMBEDDING_ERROR = "embedding_error"
    RETRIEVAL_ERROR = "retrieval_error"
    INTEGRATION_ERROR = "integration_error"
    WEBHOOK_ERROR = "webhook_error"


    @property
    def is_retryable(self) -> bool:
        """Whether this error category is a retry candidate."""
        return self in (
            ErrorCode.PROVIDER_TIMEOUT,
            ErrorCode.EXTERNAL_PROVIDER_ERROR,
            ErrorCode.RATE_LIMIT_EXCEEDED,
        )


    @property
    def is_client_error(self) -> bool:
        """Whether this error category is caused by the caller."""
        return self in (
            ErrorCode.VALIDATION_ERROR,
            ErrorCode.AUTHENTICATION_ERROR,
            ErrorCode.AUTHORIZATION_ERROR,
            ErrorCode.NOT_FOUND,
            ErrorCode.RATE_LIMIT_EXCEEDED,
        )

__all__ = [
    "ApiErrorCode",
    "ApprovalDecision",
    "ApprovalPriority",
    "ApprovalStatus",
    "ArtifactStatus",
    "ArtifactType",
    "AuditEventType",
    "AuditOutcome",
    "DocumentStatus",
    "DocumentType",
    "EmbeddingProvider",
    "EmbeddingStatus",
    "Environment",
    "ErrorCode",
    "ExternalIntegrationProvider",
    "IngestionItemStatus",
    "IngestionJobStatus",
    "IngestionSourceType",
    "IntegrationAuthType",
    "IntegrationStatus",
    "InterruptStatus",
    "InterruptType",
    "InvitationStatus",
    "JobStatus",
    "LLMProvider",
    "NotificationChannel",
    "NotificationDeliveryStatus",
    "NotificationStatus",
    "QualityGateStatus",
    "RecoveryAction",
    "RelevanceLabel",
    "RetrievalMode",
    "RetrievalPurpose",
    "RetentionAction",
    "RetentionJobStatus",
    "ReviewStatus",
    "SyncStatus",
    "SyncType",
    "TelemetryEvent",
    "TenantPlan",
    "TenantStatus",
    "UsageType",
    "UserRole",
    "UserStatus",
    "ValidationOutcome",
    "WebhookDeliveryStatus",
    "WebhookEventStatus",
    "WebhookSignatureAlgorithm",
    "WorkflowControlAction",
    "WorkflowStep",
    "WorkflowTrigger",
]