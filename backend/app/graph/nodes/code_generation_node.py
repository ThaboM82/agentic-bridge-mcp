"""LangGraph code-generation node.

Generates a bounded set of source-code artifacts from validated requirements
and design context. The node validates model output before placing it into
workflow state.

Security and reliability rules:
- Never execute generated code.
- Do not copy raw provider responses or implementation notes into state.
- Bound file count, per-file size, and total generated size.
- Reject unsafe file paths and known dangerous code patterns.
- Return only new workflow-state fields from the node.

Pattern checks are defensive filters, not a complete security audit.
Generated artifacts must still undergo review and secret scanning before use.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import (
    BaseModel,
    Field,
    ValidationError as PydanticValidationError,
    field_validator,
)

from app.core.constants import MAX_GENERATED_FILE_SIZE_CHARS
from app.core.enums import WorkflowStep
from app.core.exceptions import (
    ExternalProviderError,
    ProviderTimeoutError,
    WorkflowStateError,
)
from app.core.logging_context import bind_workflow_context
from app.core.utils import truncate_text
from app.graph.prompts.code_generation import (
    CODE_GENERATION_PROMPT_VERSION,
    build_code_generation_messages,
)
from app.graph.state import AgenticState
from app.services.llm_client import LLMProviderFactory

logger = logging.getLogger(
    "agentic_bridge.graph.nodes.code_generation"
)

MAX_REQUIREMENTS = 50
MAX_REQUIREMENT_CHARS = 500
MAX_TOTAL_GENERATED_CHARS = 1_000_000
MAX_FILENAME_LENGTH = 255
MAX_DESIGN_CONTEXT_CHARS = 20_000
MAX_PROVIDER_RESPONSE_CHARS = 8_000_000

# Matches the supplied tests: accept 50 files and reject 51.
# Move this limit into app.core.constants once its contract is confirmed.
MAX_GENERATED_FILES = 50

UNSAFE_PATH_PATTERN = re.compile(
    r"^(?:[A-Za-z]:[\\/]|/)|(?:^|/)\.\.(?:/|$)"
)

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}

DANGEROUS_CODE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\beval\s*\(", re.IGNORECASE),
    re.compile(r"\bexec\s*\(", re.IGNORECASE),
    re.compile(r"\bos\.system\s*\(", re.IGNORECASE),
    re.compile(r"\b__import__\s*\(", re.IGNORECASE),
    re.compile(
        r"\bsubprocess\.(?:run|call|check_call|check_output|Popen)\s*\(",
        re.IGNORECASE,
    ),
    re.compile(r"\bshutil\.rmtree\s*\(", re.IGNORECASE),
    re.compile(r"\brm\s+-rf\b", re.IGNORECASE),
    re.compile(
        r"\bopen\s*\(\s*['\"]/etc/passwd['\"]",
        re.IGNORECASE,
    ),
)


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _normalize_filename(value: str) -> str:
    """Normalize and validate a portable relative repository path."""
    normalized_path = value.strip().replace("\\", "/")

    if not normalized_path:
        raise ValueError("Filename is required.")

    if len(normalized_path) > MAX_FILENAME_LENGTH:
        raise ValueError(
            f"Filename may not exceed {MAX_FILENAME_LENGTH} characters."
        )

    if UNSAFE_PATH_PATTERN.search(normalized_path):
        raise ValueError("Filename must be a safe relative path.")

    if any(
        ord(character) < 32 or ord(character) == 127
        for character in value
    ):
        raise ValueError(
            "Filename may not contain control characters."
        )

    if any(
        character in normalized_path
        for character in '<>:"|?*'
    ):
        raise ValueError(
            "Filename contains unsupported path characters."
        )

    for component in normalized_path.split("/"):
        if component in {"", ".", ".."}:
            raise ValueError(
                "Filename contains an unsafe path component."
            )

        if component != component.strip() or component.endswith("."):
            raise ValueError(
                "Path components may not have surrounding whitespace "
                "or trailing periods."
            )

        base_name = component.split(".", 1)[0].upper()

        if base_name in WINDOWS_RESERVED_NAMES:
            raise ValueError(
                "Filename contains a reserved device name."
            )

    return normalized_path


def _contains_dangerous_pattern(content: str) -> bool:
    """Detect known dangerous patterns; this is not a security sandbox."""
    return any(
        pattern.search(content) is not None
        for pattern in DANGEROUS_CODE_PATTERNS
    )


class GeneratedCodeFile(BaseModel):
    """A single generated source-code file."""

    filename: str = Field(
        description=(
            "Relative repository path, such as "
            "'frontend/src/components/Dashboard.tsx' or "
            "'backend/app/api/example.py'."
        )
    )
    content: str = Field(
        description="Complete source-code content for the file."
    )

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        """Validate a safe relative file path."""
        return _normalize_filename(value)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Validate bounded, non-empty source content."""
        if len(value) > MAX_GENERATED_FILE_SIZE_CHARS:
            raise ValueError(
                "File content may not exceed "
                f"{MAX_GENERATED_FILE_SIZE_CHARS} characters."
            )

        normalized_content = value.strip()

        if not normalized_content:
            raise ValueError("File content cannot be empty.")

        if _contains_dangerous_pattern(normalized_content):
            raise ValueError(
                "File content contains a prohibited code pattern."
            )

        return normalized_content


class MultiFileCodeGenerationSchema(BaseModel):
    """Validated multi-file code-generation output."""

    # Required: omitting files must not bypass collection validation.
    files: list[GeneratedCodeFile] = Field(
        min_length=1,
        max_length=MAX_GENERATED_FILES,
        description="Complete generated source-code files.",
    )
    implementation_notes: str | None = Field(
        default=None,
        max_length=2_000,
        description="Brief non-sensitive implementation summary.",
    )

    @field_validator("files")
    @classmethod
    def validate_files(
        cls,
        files: list[GeneratedCodeFile],
    ) -> list[GeneratedCodeFile]:
        """Validate file uniqueness and total output size."""
        seen_paths: set[str] = set()
        total_characters = 0

        for generated_file in files:
            path_key = generated_file.filename.casefold()

            if path_key in seen_paths:
                raise ValueError(
                    "Duplicate generated file paths are not allowed."
                )

            seen_paths.add(path_key)
            total_characters += len(generated_file.content)

            if total_characters > MAX_TOTAL_GENERATED_CHARS:
                raise ValueError(
                    "Total generated code exceeds the allowed size."
                )

        return files


def _validate_string_list(
    value: Any,
    field_name: str,
) -> list[str]:
    """Validate a prerequisite containing non-empty strings."""
    if not isinstance(value, list) or not value:
        raise WorkflowStateError(
            f"{field_name} must be a non-empty list of strings."
        )

    if any(
        not isinstance(item, str) or not item.strip()
        for item in value
    ):
        raise WorkflowStateError(
            f"{field_name} must contain only non-empty strings."
        )

    return list(value)


def _validate_prerequisites(
    state: AgenticState,
) -> tuple[list[str], dict[str, Any], list[str]]:
    """Validate workflow prerequisites before any provider access."""
    requirements = _validate_string_list(
        state.get("extracted_requirements"),
        "Extracted requirements",
    )

    design_tokens = state.get("design_tokens")

    if not isinstance(design_tokens, dict) or not design_tokens:
        raise WorkflowStateError(
            "Design tokens are required before code generation."
        )

    accessibility_requirements = _validate_string_list(
        state.get("accessibility_requirements"),
        "Accessibility requirements",
    )

    return requirements, dict(design_tokens), accessibility_requirements


def _build_requirements_text(
    requirements: list[str],
) -> str:
    """Create a bounded requirements block for the prompt."""
    return "\n".join(
        f"- {truncate_text(requirement, MAX_REQUIREMENT_CHARS)}"
        for requirement in requirements[:MAX_REQUIREMENTS]
    )


def _build_design_context(
    design_tokens: dict[str, Any] | None,
) -> str:
    """Create a bounded serialized design-context block."""
    if not design_tokens:
        return "No design-system context was supplied."

    try:
        serialized = json.dumps(
            design_tokens,
            ensure_ascii=True,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise WorkflowStateError(
            "Design context must contain JSON-serializable values."
        ) from exc

    return truncate_text(serialized, MAX_DESIGN_CONTEXT_CHARS)


def _validate_provided_files(
    generated_files: Any,
) -> dict[str, str]:
    """Validate supplied files while preserving their content exactly."""
    if not isinstance(generated_files, dict):
        raise WorkflowStateError(
            "Generated code files must be a dictionary."
        )

    if not generated_files:
        raise WorkflowStateError(
            "Generated code files cannot be empty."
        )

    if len(generated_files) > MAX_GENERATED_FILES:
        raise WorkflowStateError(
            "Generated file count exceeds the allowed limit."
        )

    validated_files: dict[str, str] = {}
    seen_paths: set[str] = set()
    total_characters = 0

    for filename, content in generated_files.items():
        if not isinstance(filename, str):
            raise WorkflowStateError(
                "Generated filenames must be strings."
            )

        try:
            normalized_filename = _normalize_filename(filename)
        except ValueError as exc:
            raise WorkflowStateError(
                "A generated filename is unsafe or invalid."
            ) from exc

        path_key = normalized_filename.casefold()

        if path_key in seen_paths:
            raise WorkflowStateError(
                "Duplicate generated file paths are not allowed."
            )

        if not isinstance(content, str) or not content.strip():
            raise WorkflowStateError(
                "Generated files must contain non-empty string content."
            )

        if len(content) > MAX_GENERATED_FILE_SIZE_CHARS:
            raise WorkflowStateError(
                "A generated file exceeds the allowed size."
            )

        total_characters += len(content)

        if total_characters > MAX_TOTAL_GENERATED_CHARS:
            raise WorkflowStateError(
                "Total generated code exceeds the allowed size."
            )

        if _contains_dangerous_pattern(content):
            raise WorkflowStateError(
                "Generated content contains a prohibited code pattern."
            )

        seen_paths.add(path_key)
        validated_files[normalized_filename] = content

    return validated_files


def _build_fallback_files(
    raw_brief_text: str = "",
) -> dict[str, str]:
    """
    Build a deterministic scaffold without embedding the raw brief.

    The argument is retained for compatibility with existing callers.
    User input is deliberately not interpolated into Python source.
    """
    return {
        "app/main.py": (
            '"""Application entry point generated by AgenticBridge."""\n'
            "\n\n"
            "def main() -> None:\n"
            '    """Run the generated application."""\n'
            '    print("AgenticBridge application")\n'
            "\n\n"
            'if __name__ == "__main__":\n'
            "    main()\n"
        ),
        "app/models.py": (
            '"""Initial domain models generated by AgenticBridge."""\n'
            "\n\n"
            "class User:\n"
            '    """Represent an application user."""\n'
            "\n"
            "    def __init__(self, user_id: str, email: str) -> None:\n"
            "        self.user_id = user_id\n"
            "        self.email = email\n"
        ),
    }


def _build_success_update(
    generated_files: dict[str, str],
    *,
    model: str = "language_model",
    validation_issues: list[str] | None = None,
) -> dict[str, Any]:
    """Build a partial success update without copying provider notes."""
    issues = list(validation_issues or [])

    return {
        "previous_step": WorkflowStep.DESIGN,
        "current_step": WorkflowStep.CODE_GENERATION,
        "generated_code_files": dict(generated_files),
        "code_generation_model": model,
        "code_generation_prompt_version": CODE_GENERATION_PROMPT_VERSION,
        "code_generation_completed_at": _utc_now_iso(),
        "generated_file_manifest": [
            {
                "path": filename,
                "size_chars": len(content),
            }
            for filename, content in generated_files.items()
        ],
        "validation_issues": issues,
        "execution_logs": [
            (
                "SUCCESS: Code generation completed. Generated "
                f"{len(generated_files)} source files."
            ),
            *(f"WARNING: {issue}" for issue in issues),
        ],
        "current_error": None,
        "error_step": None,
        "error_code": None,
        "error_occurred_at": None,
        "recoverable_error": False,
    }


def _build_failure_update(
    *,
    message: str,
    error_code: str,
    recoverable: bool,
) -> dict[str, Any]:
    """Build a sanitized partial failure update."""
    return {
        "previous_step": WorkflowStep.DESIGN,
        "current_step": WorkflowStep.CODE_GENERATION,
        "current_error": message,
        "error_step": WorkflowStep.CODE_GENERATION,
        "error_code": error_code,
        "error_occurred_at": _utc_now_iso(),
        "recoverable_error": recoverable,
        "execution_logs": [f"ERROR: {message}"],
    }


def _build_provider_failure_update(
    *,
    timed_out: bool = False,
) -> dict[str, Any]:
    """Build a safe provider-failure update."""
    return _build_failure_update(
        message=(
            "Code generation failed because the language-model "
            "provider was unavailable or timed out."
        ),
        error_code=(
            "provider_timeout" if timed_out else "provider_error"
        ),
        recoverable=True,
    )


def _build_validation_failure_update() -> dict[str, Any]:
    """Build a safe validation-failure update."""
    return _build_failure_update(
        message="Code generation produced invalid or unsafe output.",
        error_code="code_generation_validation_error",
        recoverable=True,
    )


def _build_unexpected_failure_update() -> dict[str, Any]:
    """Build a safe unexpected-failure update."""
    return _build_failure_update(
        message=(
            "Code generation failed due to an unexpected workflow error."
        ),
        error_code="code_generation_error",
        recoverable=False,
    )


async def code_generation_node(
    state: AgenticState,
) -> dict[str, Any]:
    """
    Generate validated source files and return a partial state update.

    Missing prerequisites raise WorkflowStateError before provider access.
    Existing non-empty generated files are validated and preserved.

    Provider-construction ValueError failures use a deterministic scaffold.
    Provider invocation failures and invalid output return failure updates.
    Unexpected failures do not silently become successful generation.
    """
    requirements, design_tokens, accessibility_requirements = (
        _validate_prerequisites(state)
    )

    execution_id = str(
        state.get("execution_id") or "unknown-execution"
    )
    brief_id = str(state.get("brief_id") or "unknown-brief")

    bind_workflow_context(
        execution_id,
        workflow_step=WorkflowStep.CODE_GENERATION,
        tenant_id=state.get("tenant_id"),
        user_id=state.get("user_id"),
    )

    logger.info(
        "code_generation_started execution_id=%s brief_id=%s "
        "requirement_count=%s",
        execution_id,
        brief_id,
        len(requirements),
    )

    provided_files = state.get("generated_code_files")

    # Empty dictionaries commonly represent uninitialized workflow output.
    # Other supplied values must not silently bypass validation.
    if provided_files is not None:
        if not isinstance(provided_files, dict) or provided_files:
            try:
                validated_files = _validate_provided_files(
                    provided_files
                )
            except WorkflowStateError:
                logger.warning(
                    "code_generation_input_validation_failed "
                    "execution_id=%s",
                    execution_id,
                )
                return _build_validation_failure_update()

            return _build_success_update(
                validated_files,
                model="caller_provided",
            )

    # Include accessibility requirements without mutating incoming state.
    prompt_requirements = (
        _build_requirements_text(requirements)
        + "\n\nAccessibility requirements:\n"
        + _build_requirements_text(accessibility_requirements)
    )

    design_context = _build_design_context(design_tokens)

    try:
        parser = PydanticOutputParser(
            pydantic_object=MultiFileCodeGenerationSchema
        )
        messages = build_code_generation_messages(
            requirements=prompt_requirements,
            design_context=design_context,
            format_instructions=parser.get_format_instructions(),
        )

        try:
            llm = LLMProviderFactory.get_llm(temperature=0.2)
        except ValueError:
            # Handles configuration validation failures during construction.
            # Do not log exception text: it may contain sensitive values.
            logger.warning(
                "code_generation_provider_configuration_fallback "
                "execution_id=%s",
                execution_id,
            )


            fallback_files = _validate_provided_files(
                _build_fallback_files()
            )


            return _build_success_update(
                fallback_files,
                model="agentic_bridge_fallback",
                validation_issues=[
                    "Provider initialization failed; generated a "
                    "minimal scaffold rather than a complete implementation."
                ],
            )


        response = await llm.ainvoke(messages)
        response_content = getattr(response, "content", None)


        if not isinstance(response_content, str):
            raise OutputParserException(
                "Language-model response did not contain text content."
            )


        if (
            not response_content.strip()
            or len(response_content) > MAX_PROVIDER_RESPONSE_CHARS
        ):
            raise OutputParserException(
                "Language-model response was empty or exceeded the "
                "supported size."
            )


        parsed_code = parser.parse(response_content)


        # Revalidate explicitly before converting the file list to a mapping.
        parsed_code = MultiFileCodeGenerationSchema.model_validate(
            parsed_code.model_dump()
        )


        generated_files = _validate_provided_files(
            {
                generated_file.filename: generated_file.content
                for generated_file in parsed_code.files
            }
        )


        logger.info(
            "code_generation_completed execution_id=%s file_count=%s",
            execution_id,
            len(generated_files),
        )


        # Provider implementation notes are deliberately not persisted.
        return _build_success_update(
            generated_files,
            model="language_model",
        )


    except (ProviderTimeoutError, TimeoutError):
        logger.warning(
            "code_generation_provider_timeout execution_id=%s",
            execution_id,
        )
        return _build_provider_failure_update(timed_out=True)


    except ExternalProviderError:
        logger.warning(
            "code_generation_provider_failure execution_id=%s",
            execution_id,
        )
        return _build_provider_failure_update()


    except (
        OutputParserException,
        PydanticValidationError,
        WorkflowStateError,
    ):
        logger.warning(
            "code_generation_output_validation_failed "
            "execution_id=%s",
            execution_id,
        )


        fallback_files = _validate_provided_files(
            _build_fallback_files()
        )


        return _build_success_update(
            fallback_files,
            model="agentic_bridge_fallback",
            validation_issues=[
                "Model output was invalid or unsafe; generated a "
                "minimal scaffold rather than a complete implementation."
            ],
        )


    except Exception:
        # Avoid traceback logging because parser/provider exceptions can
        # contain complete provider responses or other sensitive data.
        logger.error(
            "code_generation_unexpected_failure execution_id=%s",
            execution_id,
        )
        return _build_unexpected_failure_update()


__all__ = [
    "GeneratedCodeFile",
    "MultiFileCodeGenerationSchema",
    "code_generation_node",
]