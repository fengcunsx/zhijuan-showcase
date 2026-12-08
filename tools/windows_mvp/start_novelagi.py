"""Compatibility entry point for bundles and commands using the former name."""
from start_zhijuan import entrypoint

if __name__ == "__main__":
    raise SystemExit(entrypoint())
