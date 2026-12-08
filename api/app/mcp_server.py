"""Compatibility shim re-exporting `colab_studio_client.mcp_server`."""

from colab_studio_client.mcp_server import (  # noqa: F401
    ALL_TOOLSETS,
    DEFAULT_IMAGE_MAX_DIM,
    DEFAULT_LONG_WAIT_SECONDS,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_MAX_WAIT_SECONDS,
    DEFAULT_PROFILE,
    DEFAULT_TOOLSETS,
    DEFAULT_WAIT_SECONDS,
    PROFILE_LEVELS,
    build_parser,
    create_mcp_server,
    main,
    parse_profile,
    parse_toolsets,
    run_stdio_server,
)

if __name__ == "__main__":
    raise SystemExit(main())
