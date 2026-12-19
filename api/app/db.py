"""Independent SQLAlchemy Store for Colab GPU Studio.

This database is deliberately separate from Atelier.  ``owner_id`` and
``project_id`` are opaque application identifiers; no Atelier package is
imported here.
"""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
    false,
    select,
    text,
)
from sqlalchemy import delete as sql_delete
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def utc_isoformat(value: datetime | None) -> str | None:
    # SQLite drops tzinfo from DateTime columns; all stored timestamps are UTC.
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


_DISPATCH_LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"colab-gpu-studio:dispatch").digest()[:8], "big", signed=True
)
_ADMISSION_LOCK_KEY = int.from_bytes(
    hashlib.sha256(b"colab-gpu-studio:admission").digest()[:8], "big", signed=True
)
_MEMORY_DISPATCH_LOCKS: dict[str, threading.Lock] = {}
_MEMORY_ADMISSION_LOCKS: dict[str, threading.Lock] = {}
_MEMORY_DISPATCH_LOCKS_GUARD = threading.Lock()


class Base(DeclarativeBase):
    pass


class CommonMixin:
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    project_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    state: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    version: Mapped[int] = mapped_column(default=0, nullable=False)
    data: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


MODELS: dict[str, type] = {}


def _entity(name: str, table: str):
    return type(name, (CommonMixin, Base), {"__tablename__": table})


# The parent API uses these ordinary tables for its own auth/storage
# boundary.  They are independent copies, not Atelier tables.
UserRow = _entity("UserRow", "users")
AssetRow = _entity("AssetRow", "assets")
SettingRow = _entity("SettingRow", "settings")
ProviderCredentialRow = _entity("ProviderCredentialRow", "provider_credentials")
NativeApiKeyRow = _entity("NativeApiKeyRow", "native_api_keys")
NativeApiPromptRow = _entity("NativeApiPromptRow", "native_api_prompts")
ReverseStageRow = _entity("ReverseStageRow", "reverse_stages")
LlmProviderRow = _entity("LlmProviderRow", "llm_providers")
LlmPresetRow = _entity("LlmPresetRow", "llm_presets")
LlmStageRow = _entity("LlmStageRow", "llm_stages")


class LlmGenerationRow(CommonMixin, Base):
    __tablename__ = "llm_generations"
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    __table_args__ = (
        Index("ix_llm_generations_owner_created", "owner_id", "created_at"),
        Index("ix_llm_generations_owner_project_created", "owner_id", "project_id", "created_at"),
        Index(
            "uq_llm_generations_owner_idempotency",
            "owner_id",
            "idempotency_key",
            unique=True,
            sqlite_where=text("idempotency_key IS NOT NULL"),
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )


class TelegramNotificationRow(CommonMixin, Base):
    __tablename__ = "telegram_notifications"
    dedupe_key: Mapped[str | None] = mapped_column(String(192), index=True, nullable=True)
    __table_args__ = (
        Index("ix_telegram_notifications_owner_dedupe", "owner_id", "dedupe_key"),
    )


class StudioSessionRow(Base):
    __tablename__ = "studio_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    expires_at: Mapped[int] = mapped_column(index=True)
    oidc_issuer: Mapped[str | None] = mapped_column(String(512))
    oidc_subject: Mapped[str | None] = mapped_column(String(255))
    oidc_provider_session: Mapped[str | None] = mapped_column(String(255))
    oidc_issued_at: Mapped[int | None]
    oidc_policy: Mapped[str | None] = mapped_column(String(64))


class StudioOidcLogoutRow(Base):
    __tablename__ = "studio_oidc_logouts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    issuer: Mapped[str] = mapped_column(String(512))
    subject: Mapped[str | None] = mapped_column(String(255))
    provider_session: Mapped[str | None] = mapped_column(String(255))
    issued_at: Mapped[int]
    expires_at: Mapped[int] = mapped_column(index=True)
    __table_args__ = (
        Index("ix_studio_oidc_logouts_issuer_subject", "issuer", "subject"),
        Index("ix_studio_oidc_logouts_issuer_session", "issuer", "provider_session"),
    )


class NativeOffloadedOutputRow(CommonMixin, Base):
    __tablename__ = "native_offloaded_outputs"

    account_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    file_id: Mapped[str] = mapped_column(String(200), nullable=False)
    source_created_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (
        Index("uq_native_offloaded_owner_file", "owner_id", "file_id", unique=True),
        Index("ix_native_offloaded_owner_source_created", "owner_id", "source_created_at"),
    )


class NativeOutputRedirectRow(CommonMixin, Base):
    __tablename__ = "native_output_redirects"

    old_file_id: Mapped[str] = mapped_column(String(200), nullable=False)
    new_file_id: Mapped[str] = mapped_column(String(200), nullable=False)
    __table_args__ = (
        Index("uq_native_redirect_owner_old", "owner_id", "old_file_id", unique=True),
    )


class DriveCleanupPreviewRow(CommonMixin, Base):
    __tablename__ = "drive_cleanup_previews"

    account_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)


class DriveCleanupJobRow(CommonMixin, Base):
    __tablename__ = "drive_cleanup_jobs"

    account_id: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    preview_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(200), nullable=False)
    __table_args__ = (
        Index("uq_drive_cleanup_owner_idempotency", "owner_id", "idempotency_key", unique=True),
    )


class DriveCleanupItemRow(CommonMixin, Base):
    __tablename__ = "drive_cleanup_items"

    job_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    __table_args__ = (
        Index("ix_drive_cleanup_items_job_state", "job_id", "state"),
    )


class DriveEncryptionJobRow(Base):
    """Scoped client-side Drive encryption migration job (encrypt / rekey / decrypt)."""

    __tablename__ = "drive_encryption_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    subdir: Mapped[str] = mapped_column(String(256), nullable=False)
    direction: Mapped[str] = mapped_column(String(32), nullable=False)
    preview_id: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(200), nullable=False)
    policy_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    target_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scope_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    state: Mapped[str] = mapped_column(String(32), default="queued", server_default="queued", nullable=False)
    progress_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index(
            "uq_drive_enc_jobs_scope_idempotency",
            "owner_id",
            "account_id",
            "subdir",
            "idempotency_key",
            unique=True,
        ),
        Index("ix_drive_enc_jobs_scope_state", "owner_id", "account_id", "subdir", "state"),
        Index("ix_drive_enc_jobs_state_lease", "state", "lease_until"),
        Index("ix_drive_enc_jobs_account_id", "account_id"),
        Index("ix_drive_enc_jobs_preview_id", "preview_id"),
        Index("ix_drive_enc_jobs_owner_created", "owner_id", "created_at"),
    )


class DriveEncryptionItemRow(Base):
    """Per-file checkpoint state machine item for a Drive encryption migration job.

    Note: ``upload_session_ref`` MUST store only ``encrypt_secret(...)`` ciphertext
    and MUST NEVER be returned in any API response.
    """

    __tablename__ = "drive_encryption_items"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    old_file_id: Mapped[str] = mapped_column(String(200), nullable=False)
    source_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_parent_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    source_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    new_file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    target_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    target_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    plain_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    plain_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    target_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    staged_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    upload_session_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    confirmed_offset: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0", nullable=False)
    checkpoint: Mapped[str] = mapped_column(String(32), default="pending", server_default="pending", nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="pending", server_default="pending", nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    meta_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index("uq_drive_enc_items_job_old_file", "job_id", "old_file_id", unique=True),
        Index("ix_drive_enc_items_job_state", "job_id", "state"),
        Index("ix_drive_enc_items_old_file_id", "old_file_id"),
        Index("ix_drive_enc_items_new_file_id", "new_file_id"),
    )


class DriveWorkspaceEntryRow(Base):
    """Scoped logical-to-Drive mapping for encrypted & plaintext workspace files."""

    __tablename__ = "drive_workspace_entries"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    subdir: Mapped[str] = mapped_column(String(256), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    relpath: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    remote_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    remote_md5: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plain_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    plain_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    encrypted: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false(), nullable=False)
    key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    supersedes_file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    supersedes_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    state: Mapped[str] = mapped_column(String(32), default="active", server_default="active", nullable=False)
    conflict_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    meta_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index(
            "uq_drive_ws_entries_scope_cat_path",
            "owner_id",
            "account_id",
            "subdir",
            "category",
            "relpath",
            unique=True,
        ),
        Index("ix_drive_ws_entries_scope_file", "owner_id", "account_id", "subdir", "file_id"),
        Index("ix_drive_ws_entries_scope_state", "owner_id", "account_id", "subdir", "state"),
        Index("ix_drive_ws_entries_scope_key_id", "owner_id", "account_id", "subdir", "key_id"),
    )


class DriveAccountMigrationPreviewRow(Base):
    """Immutable server-side preview snapshot for cross-account Google Drive migration."""

    __tablename__ = "drive_account_migration_previews"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    snapshot_digest: Mapped[str] = mapped_column(String(128), nullable=False)
    scope_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    options_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    report_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    state: Mapped[str] = mapped_column(String(32), default="ready", server_default="ready", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index("ix_drive_acct_mig_previews_owner_kind_created", "owner_id", "kind", "created_at"),
        Index("ix_drive_acct_mig_previews_owner_expires", "owner_id", "expires_at"),
        Index("ix_drive_acct_mig_previews_job_id", "job_id"),
    )


class DriveAccountMigrationJobRow(Base):
    """Cross-account Google Drive migration job with lease epoch fencing and cutover commit proof."""

    __tablename__ = "drive_account_migration_jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    preview_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drive_account_migration_previews.id"), nullable=False
    )
    idempotency_key: Mapped[str] = mapped_column(String(200), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    source_account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    target_account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    subdir: Mapped[str] = mapped_column(String(256), nullable=False)
    source_identity_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    target_identity_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    topology_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    options_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    progress_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    key_prep_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    publish_guard_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    cutover_summary_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    cutover_committed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    validation_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    finalization_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    phase_mode: Mapped[str] = mapped_column(String(32), default="standard", server_default="standard", nullable=False)
    paused_from_state: Mapped[str | None] = mapped_column(String(32), nullable=True)
    state: Mapped[str] = mapped_column(String(32), default="queued", server_default="queued", nullable=False)
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    lease_epoch: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    lease_token: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index(
            "uq_drive_acct_mig_jobs_owner_idempotency",
            "owner_id",
            "idempotency_key",
            unique=True,
        ),
        Index("uq_drive_acct_mig_jobs_preview_id", "preview_id", unique=True),
        Index("ix_drive_acct_mig_jobs_owner_state", "owner_id", "state"),
        Index("ix_drive_acct_mig_jobs_state_lease", "state", "lease_until"),
        Index("ix_drive_acct_mig_jobs_owner_created", "owner_id", "created_at"),
    )


class DriveAccountMigrationItemRow(Base):
    """Per-file frozen manifest row written at preview time and progressed via checkpoints."""

    __tablename__ = "drive_account_migration_items"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    preview_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drive_account_migration_previews.id"), nullable=False
    )
    job_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("drive_account_migration_jobs.id"), nullable=True
    )
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    old_file_id: Mapped[str] = mapped_column(String(200), nullable=False)
    bucket: Mapped[str] = mapped_column(String(64), nullable=False)
    category: Mapped[str | None] = mapped_column(String(32), nullable=True)
    group_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_parent_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    source_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_relpath: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    source_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_encrypted: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false(), nullable=False)
    target_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    target_parent_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    target_parent_chain_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    target_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    target_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    target_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    target_key_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plain_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plain_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    target_origin: Mapped[str | None] = mapped_column(String(32), nullable=True)
    effective_transport: Mapped[str | None] = mapped_column(String(32), nullable=True)
    checkpoint: Mapped[str] = mapped_column(String(32), default="pending", server_default="pending", nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="pending", server_default="pending", nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    cleanup_eligible: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false(), nullable=False)
    publish_evidence_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    trash_evidence_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    meta_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index("uq_drive_acct_mig_items_preview_old_file", "preview_id", "old_file_id", unique=True),
        Index("ix_drive_acct_mig_items_job_bucket_ckpt", "job_id", "bucket", "checkpoint"),
        Index("ix_drive_acct_mig_items_job_state", "job_id", "state"),
        Index("ix_drive_acct_mig_items_old_file_id", "old_file_id"),
        Index("ix_drive_acct_mig_items_new_file_id", "new_file_id"),
    )


class DriveAccountMigrationRefRow(Base):
    """Business reference and dependency mapping row bound to a migration preview and job."""

    __tablename__ = "drive_account_migration_refs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    preview_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drive_account_migration_previews.id"), nullable=False
    )
    job_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("drive_account_migration_jobs.id"), nullable=True
    )
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    item_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("drive_account_migration_items.id"), nullable=True
    )
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(64), nullable=False)
    group_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    expected_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    mapping_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index(
            "uq_drive_acct_mig_refs_preview_entity",
            "preview_id",
            "entity_type",
            "entity_id",
            "role",
            unique=True,
        ),
        Index("ix_drive_acct_mig_refs_job_entity", "job_id", "entity_type"),
        Index("ix_drive_acct_mig_refs_item_id", "item_id"),
    )


class DriveAccountMigrationAttemptRow(Base):
    """Per-attempt upload session and staging ledger for idempotent Drive writes.

    Note: ``upload_session_ref`` MUST store only ``encrypt_secret(...)`` ciphertext
    and MUST NEVER be returned in any API response.
    """

    __tablename__ = "drive_account_migration_attempts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    item_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drive_account_migration_items.id"), nullable=False
    )
    job_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drive_account_migration_jobs.id"), nullable=False
    )
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False)
    lease_epoch: Mapped[int] = mapped_column(Integer, nullable=False)
    new_file_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    target_digest: Mapped[str | None] = mapped_column(String(128), nullable=True)
    target_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    staged_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    upload_session_ref: Mapped[str | None] = mapped_column(Text, nullable=True)
    confirmed_offset: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0", nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="active", server_default="active", nullable=False)
    meta_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index("uq_drive_acct_mig_attempts_item_attempt", "item_id", "attempt", unique=True),
        Index("ix_drive_acct_mig_attempts_job_state", "job_id", "state"),
        Index("ix_drive_acct_mig_attempts_new_file_id", "new_file_id"),
    )


class DriveAccountMigrationGuardRow(Base):
    """Owner-level cross-process mutex and restart-safe publish protection guard."""

    __tablename__ = "drive_account_migration_guards"

    owner_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    job_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drive_account_migration_jobs.id"), nullable=False
    )
    source_account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    target_account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    subdir: Mapped[str] = mapped_column(String(256), nullable=False)
    guard_phase: Mapped[str] = mapped_column(String(32), nullable=False)
    publish_scope_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index("uq_drive_acct_mig_guards_job_id", "job_id", unique=True),
    )


class DriveAccountMigrationCommandRow(Base):
    """Idempotency ledger for side-effecting cross-account migration commands."""

    __tablename__ = "drive_account_migration_commands"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(200), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    job_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("drive_account_migration_jobs.id"), nullable=True
    )
    state: Mapped[str] = mapped_column(String(32), default="in_progress", server_default="in_progress", nullable=False)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index(
            "uq_drive_acct_mig_commands_owner_key",
            "owner_id",
            "idempotency_key",
            unique=True,
        ),
        Index("ix_drive_acct_mig_commands_job_id", "job_id"),
    )


class DriveOutputLocationRow(Base):
    """Durable physical-drive location index for both migrated and retained outputs."""

    __tablename__ = "drive_output_locations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    file_id: Mapped[str] = mapped_column(String(200), nullable=False)
    account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    subdir: Mapped[str] = mapped_column(String(256), nullable=False)
    remote_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    migration_job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    meta_json: Mapped[dict | None] = mapped_column(JSON, default=dict, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    __table_args__ = (
        Index("uq_drive_output_locations_owner_file", "owner_id", "file_id", unique=True),
        Index("ix_drive_output_locations_owner_acct_subdir", "owner_id", "account_id", "subdir"),
    )


MODELS.update(
    {
        "users": UserRow,
        "assets": AssetRow,
        "settings": SettingRow,
        "provider_credentials": ProviderCredentialRow,
        "native_api_keys": NativeApiKeyRow,
        "native_api_prompts": NativeApiPromptRow,
        "reverse_stages": ReverseStageRow,
        "telegram_notifications": TelegramNotificationRow,
        "llm_providers": LlmProviderRow,
        "llm_presets": LlmPresetRow,
        "llm_generations": LlmGenerationRow,
        "llm_stages": LlmStageRow,
        "native_offloaded_outputs": NativeOffloadedOutputRow,
        "native_output_redirects": NativeOutputRedirectRow,
        "drive_cleanup_previews": DriveCleanupPreviewRow,
        "drive_cleanup_jobs": DriveCleanupJobRow,
        "drive_cleanup_items": DriveCleanupItemRow,
    }
)


def _sqlite_wal(connection, _record) -> None:
    """WAL + memory temp + page cache + mmap to minimize lock contention and disk I/O."""
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA cache_size=-16000")
    connection.execute("PRAGMA mmap_size=67108864")
    connection.execute("PRAGMA busy_timeout=30000")


class Store:
    MODELS = MODELS

    def __init__(self, url: str | None = None):
        self.url = url or os.environ.get("DATABASE_URL", "sqlite:///./colab-gpu-studio.db")
        if self.url.startswith("sqlite:///") and not self.url.endswith(":memory:"):
            Path(self.url.removeprefix("sqlite:///")).expanduser().parent.mkdir(parents=True, exist_ok=True)
        # 调度器、看门狗和接口会同时写 SQLite；默认 5 秒锁等待太短，
        # 会直接抛 OperationalError（database is locked）让任务失败（#30）。
        is_sqlite = self.url.startswith("sqlite")
        is_memory_sqlite = self.url in {"sqlite:///:memory:", "sqlite://"}
        connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
        kwargs: dict = {}
        if is_memory_sqlite:
            kwargs["poolclass"] = StaticPool
        elif is_sqlite:
            kwargs["pool_size"] = 4
            kwargs["max_overflow"] = 4
        else:
            kwargs["pool_pre_ping"] = True
        self._memory_lock = threading.RLock()
        self._schema_lock = threading.Lock()
        self._gpu_schema_ready = False
        self._bootstrapped_owners: set[str] = set()
        self._dispatch_state = threading.local()
        self.engine = create_engine(self.url, connect_args=connect_args, **kwargs)
        if self.engine.dialect.name == "sqlite" and self.engine.url.database not in {None, "", ":memory:"}:
            event.listen(self.engine, "connect", _sqlite_wal)
        self.Session = sessionmaker(self.engine, expire_on_commit=False, class_=Session)
        self.create_all()

    def begin_immediate(self, session: Session) -> None:
        """Acquire SQLite's write lock up front so read-then-write never deadlocks on lock upgrade."""
        if self.engine.dialect.name == "sqlite":
            session.execute(text("BEGIN IMMEDIATE"))

    def create_all(self) -> None:
        with self.schema_lock():
            Base.metadata.create_all(self.engine)

    @contextmanager
    def schema_lock(self):
        """Serialize schema initialization, including across SQLite processes."""
        with self.db_lock(), self._schema_lock:
            lock_path = self._sqlite_dispatch_lock_path()
            if lock_path is None:
                yield
                return
            from .filelocks import file_lock

            schema_path = lock_path.with_name(lock_path.name.replace(".dispatch.lock", ".schema.lock"))
            with schema_path.open("a+") as handle:
                with file_lock(handle):
                    yield

    @contextmanager
    def db_lock(self):
        """Serialize use of StaticPool's single in-memory SQLite connection."""
        if self.engine.dialect.name == "sqlite" and self.engine.url.database in {None, ":memory:"}:
            with self._memory_lock:
                yield
        else:
            with nullcontext():
                yield

    def _model(self, kind: str):
        try:
            return MODELS[kind]
        except KeyError as exc:
            raise ValueError(f"未知实体类型: {kind}") from exc

    @staticmethod
    def _row(row):
        if row is None:
            return None
        reserved = {"id", "owner_id", "project_id", "state", "version", "created_at", "updated_at"}
        result = {
            "id": row.id,
            "owner_id": row.owner_id,
            "project_id": row.project_id,
            "created_at": utc_isoformat(row.created_at),
            "updated_at": utc_isoformat(row.updated_at),
        }
        result.update({key: value for key, value in (row.data or {}).items() if key not in reserved})
        if row.state is not None:
            result["state"] = row.state
        if row.version:
            result["version"] = row.version
        return result

    def create(self, kind, owner_id, data, project_id=None, record_id=None):
        model = self._model(kind)
        if not isinstance(data, dict):
            raise ValueError("data必须是对象")
        payload = dict(data)
        row = model(
            id=record_id or uuid.uuid4().hex,
            owner_id=owner_id,
            project_id=project_id if project_id is not None else payload.get("project_id"),
            state=payload.get("state"),
            data=payload,
            version=0,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        with self.db_lock():
            with self.Session.begin() as session:
                self.begin_immediate(session)
                session.add(row)
                session.flush()
        return self._row(row)

    def get(self, kind, id, owner_id=None):
        model = self._model(kind)
        with self.db_lock():
            with self.Session() as session:
                stmt = select(model).where(model.id == id)
                if owner_id is not None:
                    stmt = stmt.where(model.owner_id == owner_id)
                return self._row(session.scalar(stmt))

    def get_many(self, kind, ids, owner_id=None) -> dict[str, dict]:
        unique_ids = list(dict.fromkeys(str(i) for i in ids if isinstance(i, str) and i))
        if not unique_ids:
            return {}
        model = self._model(kind)
        with self.db_lock():
            with self.Session() as session:
                stmt = select(model).where(model.id.in_(unique_ids))
                if owner_id is not None:
                    stmt = stmt.where(model.owner_id == owner_id)
                return {row.id: self._row(row) for row in session.scalars(stmt).all()}

    def list(self, kind, owner_id=None, project_id=None):
        model = self._model(kind)
        with self.db_lock():
            with self.Session() as session:
                stmt = select(model).order_by(model.created_at.desc())
                if owner_id is not None:
                    stmt = stmt.where(model.owner_id == owner_id)
                if project_id is not None:
                    stmt = stmt.where(model.project_id == project_id)
                return [self._row(row) for row in session.scalars(stmt).all()]

    def update(self, kind, id, patch, owner_id=None):
        model = self._model(kind)
        with self.db_lock():
            with self.Session.begin() as session:
                self.begin_immediate(session)
                stmt = select(model).where(model.id == id)
                if owner_id is not None:
                    stmt = stmt.where(model.owner_id == owner_id)
                row = session.scalar(stmt)
                if row is None:
                    raise KeyError(id)
                row.data = {**(row.data or {}), **dict(patch)}
                if "state" in patch:
                    row.state = patch["state"]
                if "project_id" in patch:
                    row.project_id = patch["project_id"]
                row.version += 1
                row.updated_at = utcnow()
                session.flush()
                return self._row(row)

    def delete(self, kind, id, owner_id=None):
        model = self._model(kind)
        with self.db_lock():
            with self.Session.begin() as session:
                self.begin_immediate(session)
                stmt = sql_delete(model).where(model.id == id)
                if owner_id is not None:
                    stmt = stmt.where(model.owner_id == owner_id)
                if not session.execute(stmt).rowcount:
                    raise KeyError(id)
        return True

    def _sqlite_dispatch_lock_path(self) -> Path | None:
        if self.engine.dialect.name != "sqlite":
            return None
        database = self.engine.url.database
        if not database or database == ":memory:":
            return None
        path = Path(database).expanduser().resolve()
        return path.with_name(path.name + ".dispatch.lock")

    def _sqlite_admission_lock_path(self) -> Path | None:
        if self.engine.dialect.name != "sqlite":
            return None
        database = self.engine.url.database
        if not database or database == ":memory:":
            return None
        path = Path(database).expanduser().resolve()
        return path.with_name(path.name + ".admission.lock")

    def _dispatch_enter(self) -> None:
        self._dispatch_state.depth = getattr(self._dispatch_state, "depth", 0) + 1

    def _dispatch_exit(self) -> None:
        depth = getattr(self._dispatch_state, "depth", 0)
        self._dispatch_state.depth = max(0, depth - 1)

    def _dispatch_held_by_current_thread(self) -> bool:
        return bool(getattr(self._dispatch_state, "depth", 0))

    @contextmanager
    def upload_lock(self, identity):
        """Non-blocking, database-scoped upload coordination; released on crash."""
        key = hashlib.sha256(identity.encode()).hexdigest()
        if self.engine.dialect.name == 'postgresql':
            lock_key = int.from_bytes(bytes.fromhex(key)[:8], 'big', signed=True)
            with self.engine.connect() as connection:
                acquired = bool(connection.execute(text('SELECT pg_try_advisory_lock(:key)'), {'key': lock_key}).scalar())
                try:
                    yield acquired
                finally:
                    if acquired:
                        connection.execute(text('SELECT pg_advisory_unlock(:key)'), {'key': lock_key})
            return
        if self.engine.dialect.name != 'sqlite':
            raise RuntimeError('unsupported upload lock dialect')
        path = self._sqlite_dispatch_lock_path()
        if path is None:
            with _MEMORY_DISPATCH_LOCKS_GUARD:
                lock = _MEMORY_DISPATCH_LOCKS.setdefault(f'upload:{id(self.engine)}:{key}', threading.Lock())
            acquired = lock.acquire(blocking=False)
            try:
                yield acquired
            finally:
                if acquired:
                    lock.release()
            return
        from .filelocks import file_lock

        path = path.with_name(path.name + '.upload.' + key)
        with path.open('a+') as handle:
            with file_lock(handle, blocking=False) as acquired:
                yield acquired

    @contextmanager
    def admission_lock(self, timeout=1.0):
        """Serialize admissions without waiting on a long scheduler snapshot.

        ``dispatch_lock`` is also used around scheduler/watchdog list scans.  A
        large historical job snapshot can therefore outlive the HTTP timeout,
        even though admission only needs the database transaction to be
        atomic.  Admissions always use the separate cross-process lock, even
        when a caller already holds ``dispatch_lock``.
        """
        import time

        deadline = time.monotonic() + timeout
        while True:
            with self._admission_try_lock() as acquired:
                if acquired:
                    yield True
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield False
                return
            time.sleep(min(0.01, remaining))

    @contextmanager
    def _admission_try_lock(self):
        """Try the admission-only lock once, without touching dispatch state."""
        if self.engine.dialect.name == "postgresql":
            connection = self.engine.connect()
            acquired = False
            try:
                acquired = bool(
                    connection.execute(
                        text("SELECT pg_try_advisory_lock(:lock_key)"),
                        {"lock_key": _ADMISSION_LOCK_KEY},
                    ).scalar()
                )
                yield acquired
            finally:
                try:
                    if acquired:
                        connection.execute(
                            text("SELECT pg_advisory_unlock(:lock_key)"),
                            {"lock_key": _ADMISSION_LOCK_KEY},
                        )
                finally:
                    connection.close()
            return

        lock_path = self._sqlite_admission_lock_path()
        if lock_path is None and self.engine.dialect.name == "sqlite":
            with _MEMORY_DISPATCH_LOCKS_GUARD:
                lock = _MEMORY_ADMISSION_LOCKS.setdefault(self.url, threading.Lock())
            acquired = lock.acquire(blocking=False)
            try:
                yield acquired
            finally:
                if acquired:
                    lock.release()
            return
        if lock_path is not None:
            from .filelocks import file_lock

            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a+") as lock_file:
                with file_lock(lock_file, blocking=False) as acquired:
                    yield acquired
            return
        raise RuntimeError(f"不支持的数据库准入锁方言: {self.engine.dialect.name}")

    @contextmanager
    def dispatch_lock(self):
        """Non-blocking cross-process lock for short scheduler ticks."""
        if self.engine.dialect.name == "postgresql":
            connection = self.engine.connect()
            acquired = False
            try:
                acquired = bool(
                    connection.execute(
                        text("SELECT pg_try_advisory_lock(:lock_key)"),
                        {"lock_key": _DISPATCH_LOCK_KEY},
                    ).scalar()
                )
                if acquired:
                    self._dispatch_enter()
                yield acquired
            finally:
                try:
                    if acquired:
                        connection.execute(
                            text("SELECT pg_advisory_unlock(:lock_key)"),
                            {"lock_key": _DISPATCH_LOCK_KEY},
                        )
                finally:
                    if acquired:
                        self._dispatch_exit()
                    connection.close()
            return

        lock_path = self._sqlite_dispatch_lock_path()
        if lock_path is None and self.engine.dialect.name == "sqlite":
            with _MEMORY_DISPATCH_LOCKS_GUARD:
                lock = _MEMORY_DISPATCH_LOCKS.setdefault(self.url, threading.Lock())
            acquired = lock.acquire(blocking=False)
            try:
                if acquired:
                    self._dispatch_enter()
                yield acquired
            finally:
                if acquired:
                    self._dispatch_exit()
                    lock.release()
            return
        if lock_path is not None:
            from .filelocks import file_lock

            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a+") as lock_file:
                with file_lock(lock_file, blocking=False) as acquired:
                    if not acquired:
                        yield False
                        return
                    try:
                        self._dispatch_enter()
                        yield True
                    finally:
                        self._dispatch_exit()
            return
        raise RuntimeError(f"不支持的数据库调度锁方言: {self.engine.dialect.name}")
