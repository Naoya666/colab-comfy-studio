"""Compatibility shim re-exporting `colab_studio_client.client`."""

from colab_studio_client.client import (  # noqa: F401
    DEFAULT_LARGE_SEED,
    StudioClient,
    StudioClientError,
    has_st_placeholders,
    load_json_file,
    normalize_native_workflow_path,
    parse_workflow_ref,
    substitute_st_placeholders,
)
