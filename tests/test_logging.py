
import logging


def test_logging(tmp_path):
    log_file = tmp_path / "test_api.log"

    logger = logging.getLogger("test_logger")
    logger.setLevel(logging.INFO)

    handler = logging.FileHandler(log_file)
    logger.addHandler(handler)

    try:
        logger.info("Test prediction log")
        handler.flush()

        assert log_file.exists()
        assert "Test prediction log" in log_file.read_text()

    finally:
        logger.removeHandler(handler)
        handler.close()
