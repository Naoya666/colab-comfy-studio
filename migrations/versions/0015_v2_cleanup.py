"""Drop retired gpu_model_dependencies table, clean retired creation settings, and normalize transferring instances."""

import json

from alembic import op
from sqlalchemy import inspect, text

revision = "0015_v2_cleanup"
down_revision = "0014_remove_projects"
branch_labels = None
depends_on = None

RETIRED_SETTING_PREFIXES = (
    "creation-workflow-prefs:",
    "creation-workflow-prefs-",
    "creation-api:",
    "creation-api-config:",
    "creation_api_config:",
    "creation-output-transport:",
    "creation_output_transport:",
    "fixed-prompts:",
    "fixed_prompts:",
)
RETIRED_SETTING_IDS = frozenset({
    "creation_api_config",
    "creation_output_transport",
})


def upgrade():
    bind = op.get_bind()
    bind.execute(text("DROP TABLE IF EXISTS gpu_model_dependencies"))

    tables = set(inspect(bind).get_table_names())

    if "settings" in tables:
        rows = bind.execute(text("SELECT id, data FROM settings")).fetchall()
        to_delete: list[str] = []
        for row in rows:
            sid = str(row[0] or "")
            raw = row[1]
            if sid in RETIRED_SETTING_IDS or any(sid.startswith(prefix) for prefix in RETIRED_SETTING_PREFIXES):
                to_delete.append(sid)
                continue
            parsed = raw if isinstance(raw, dict) else None
            if parsed is None and isinstance(raw, (str, bytes, bytearray)):
                try:
                    loaded = json.loads(raw)
                    if isinstance(loaded, dict):
                        parsed = loaded
                except Exception:
                    parsed = None
            if isinstance(parsed, dict) and parsed.get("kind") == "fixed_prompts":
                to_delete.append(sid)
        for sid in to_delete:
            bind.execute(text("DELETE FROM settings WHERE id = :id"), {"id": sid})

    if "gpu_instances" in tables:
        inst_rows = bind.execute(
            text("SELECT id, data FROM gpu_instances WHERE state = 'transferring'")
        ).fetchall()
        for row in inst_rows:
            iid = row[0]
            raw = row[1]
            if isinstance(raw, dict):
                payload = dict(raw)
                payload["state"] = "unknown"
                bind.execute(
                    text("UPDATE gpu_instances SET state = 'unknown', data = :data WHERE id = :id"),
                    {"data": json.dumps(payload, ensure_ascii=False), "id": iid},
                )
            elif isinstance(raw, (str, bytes, bytearray)):
                try:
                    payload = json.loads(raw)
                except Exception:
                    payload = None
                if isinstance(payload, dict):
                    payload["state"] = "unknown"
                    bind.execute(
                        text("UPDATE gpu_instances SET state = 'unknown', data = :data WHERE id = :id"),
                        {"data": json.dumps(payload, ensure_ascii=False), "id": iid},
                    )
                else:
                    bind.execute(
                        text("UPDATE gpu_instances SET state = 'unknown' WHERE id = :id"),
                        {"id": iid},
                    )
            else:
                bind.execute(
                    text("UPDATE gpu_instances SET state = 'unknown' WHERE id = :id"),
                    {"id": iid},
                )


def downgrade():
    raise RuntimeError("v2 架构清理迁移不可回退；请恢复迁移前备份。")
