"""Shared transport validation/assembly for canonical import payloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from local_rag_backend.core.services.external_canonical import (
    REPOGPT_CODE_UNITS_KIND,
    REPOGPT_CODE_UNITS_SCHEMA_VERSION,
    normalize_external_canonical_payload,
    repogpt_document_metadata,
)
from local_rag_backend.core.use_cases.docs_import_canonical import (
    CanonicalImportDocumentInput,
    CanonicalImportRequestInput,
)


class CanonicalImportDocumentPayload(BaseModel):
    # Producer fields must survive validation/serialization until the DTO projection.
    model_config = ConfigDict(extra="allow")

    external_id: str = Field(..., min_length=1, max_length=512)
    content: str = Field(..., min_length=1, max_length=20000)
    source_id: str | None = Field(default=None, max_length=1024)
    metadata: dict[str, Any] | None = None

    @field_validator("external_id")
    @classmethod
    def _external_id_not_blank(cls, value: str) -> str:
        value2 = value.strip()
        if not value2:
            raise ValueError("external_id must not be blank")
        return value2

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class CanonicalImportStats(BaseModel):
    model_config = ConfigDict(extra="allow")

    failed_files: int = Field(default=0, ge=0, strict=True)
    error_count: int = Field(default=0, ge=0, strict=True)


class CanonicalImportPayload(BaseModel):
    # Retain producer identity and failure evidence when passing a validated payload on.
    model_config = ConfigDict(extra="allow")

    scope: str = Field(..., min_length=1, max_length=512)
    snapshot_id: str = Field(..., min_length=1, max_length=512)
    replace_scope: StrictBool = False
    stats: CanonicalImportStats | None = None
    failures: list[dict[str, Any]] | None = None
    documents: list[CanonicalImportDocumentPayload] = Field(default_factory=list, max_length=5000)

    @field_validator("scope", "snapshot_id")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value2 = value.strip()
        if not value2:
            raise ValueError("value must not be blank")
        return value2

    @model_validator(mode="after")
    def _validate_unique_external_ids(self) -> CanonicalImportPayload:
        producer_fields = self.model_extra or {}
        if not self.documents and not (
            producer_fields.get("kind") == REPOGPT_CODE_UNITS_KIND
            and producer_fields.get("schema_version") == REPOGPT_CODE_UNITS_SCHEMA_VERSION
        ):
            raise ValueError("canonical imports require a non-empty documents list")
        seen: set[str] = set()
        duplicates: list[str] = []
        for document in self.documents:
            external_id = str(document.external_id).strip()
            if external_id in seen:
                duplicates.append(external_id)
            seen.add(external_id)
        if duplicates:
            raise ValueError(
                "documents.external_id values must be unique per canonical import: "
                + ", ".join(sorted(set(duplicates))[:10])
            )
        return self


def validate_canonical_import_payload(payload: Mapping[str, Any]) -> CanonicalImportPayload:
    """Validate and normalize a canonical import payload from any transport."""
    return CanonicalImportPayload.model_validate(normalize_external_canonical_payload(payload))


def resolve_canonical_import_replace_scope(
    payload: CanonicalImportPayload,
    *,
    replace_scope_override: bool | None = None,
) -> bool:
    replace_scope = (
        bool(replace_scope_override)
        if replace_scope_override is not None
        else bool(payload.replace_scope)
    )
    producer_fields = payload.model_extra or {}
    completion = producer_fields.get("completion")
    incomplete_tr3v0r = producer_fields.get("kind") == "tr3v0r-canonical-rag" and (
        not isinstance(completion, dict) or completion.get("complete") is not True
    )
    chat_errors = payload.stats is not None and payload.stats.error_count > 0
    if replace_scope and (
        incomplete_tr3v0r
        or chat_errors
        or (payload.stats is not None and payload.stats.failed_files > 0)
        or payload.failures
    ):
        raise ValueError(
            "Partial canonical exports cannot replace a scope. "
            "Use explicit upsert-only mode (replace_scope=false or --upsert-only) "
            "to preserve documents absent from this export."
        )
    if (
        replace_scope
        and not payload.replace_scope
        and producer_fields.get("kind")
        in (REPOGPT_CODE_UNITS_KIND, "chat-units", "tr3v0r-canonical-rag")
    ):
        raise ValueError(
            "Canonical producer export does not authorize scope replacement. "
            "Import in upsert-only mode (replace_scope=false or --upsert-only)."
        )
    return replace_scope


def build_canonical_import_request_input(
    payload: CanonicalImportPayload,
    *,
    source: str,
    replace_scope_override: bool | None = None,
) -> CanonicalImportRequestInput:
    return CanonicalImportRequestInput(
        scope=payload.scope,
        snapshot_id=payload.snapshot_id,
        replace_scope=resolve_canonical_import_replace_scope(
            payload,
            replace_scope_override=replace_scope_override,
        ),
        documents=tuple(
            CanonicalImportDocumentInput(
                external_id=item.external_id,
                content=item.content,
                source_id=item.source_id,
                metadata=(
                    repogpt_document_metadata(item.model_dump())
                    if (payload.model_extra or {}).get("kind") == "code-units"
                    else item.metadata
                ),
            )
            for item in payload.documents
        ),
        source=source,
        allow_empty=(payload.model_extra or {}).get("kind") == REPOGPT_CODE_UNITS_KIND,
    )


def build_canonical_import_request_input_from_raw(
    payload: Mapping[str, Any],
    *,
    source: str,
    replace_scope_override: bool | None = None,
) -> CanonicalImportRequestInput:
    """Validate raw payload data and adapt it to the internal import request DTO."""
    return build_canonical_import_request_input(
        validate_canonical_import_payload(payload),
        source=source,
        replace_scope_override=replace_scope_override,
    )


__all__ = [
    "CanonicalImportDocumentPayload",
    "CanonicalImportPayload",
    "build_canonical_import_request_input",
    "build_canonical_import_request_input_from_raw",
    "resolve_canonical_import_replace_scope",
    "validate_canonical_import_payload",
]
