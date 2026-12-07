"""Compatibility shim re-exporting `colab_studio_client.cli`."""

from colab_studio_client.cli import (  # noqa: F401
    CONFIG_PATH,
    build_parser,
    main,
)

if __name__ == "__main__":
    raise SystemExit(main())
