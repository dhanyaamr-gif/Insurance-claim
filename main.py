"""Model-first project entry point."""

from src.common.settings import get_settings
from src.common.logging import configure_logging


def main() -> int:
    settings = get_settings()
    logger = configure_logging(settings.log_dir)
    logger.info("Model-first pipeline is initialized; no inference pipeline is enabled in Phase 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
