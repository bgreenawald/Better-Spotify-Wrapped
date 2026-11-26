import contextlib
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
from dotenv import load_dotenv

# Only override environment variables in explicit local/test scenarios to prevent overwriting deploy-time env vars
should_override = os.environ.get("ENVIRONMENT", "") in ["local", "dev", "development", "test"]
load_dotenv(override=should_override)

# Configure logging
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def get_db_path() -> str:
    """Get the path to the DuckDB database from environment or default.

    Returns:
        str: Path to the DuckDB database file.
    """
    db_path = os.getenv("MUSIC_DB", "data/db/music.db")

    # Expand environment variables and user home before checking
    expanded_path = os.path.expanduser(os.path.expandvars(db_path))

    # Check if it's an in-memory database (skip existence check for in-memory DBs)
    is_memory = expanded_path == ":memory:"
    if not is_memory and not Path(expanded_path).exists():
        logger.error(
            "DuckDB database file not found at resolved path '%s' (expected file-backed DuckDB database)",
            expanded_path,
        )
        raise OSError(
            f"DuckDB database file not found at resolved path '{expanded_path}' (expected file-backed DuckDB database)"
        )

    return expanded_path


class DatabaseUnavailableError(RuntimeError):
    """The database exists but cannot be opened right now.

    Raised in place of `duckdb.IOException`, whose message is a lock-file
    diagnostic. The usual cause is another process holding the write lock
    (an `slopify ingest-*` run); the message says so and says what to do.
    """


def get_db_connection() -> duckdb.DuckDBPyConnection:
    """Establish a connection to the DuckDB database.

    A file database is opened read-only: the dashboard never writes, and
    read-only connections can share the file with each other. An in-memory
    database cannot be opened read-only (DuckDB rejects it), so `:memory:`
    is opened normally.

    Returns:
        duckdb.DuckDBPyConnection: Connection object to the DuckDB database.

    Raises:
        OSError: The database file does not exist.
        DatabaseUnavailableError: The file is locked or otherwise unreadable.
    """
    db_path = get_db_path()
    try:
        conn = duckdb.connect(database=db_path, read_only=db_path != ":memory:")
    except duckdb.IOException as e:
        logger.error("Could not open DuckDB database at %s: %s", db_path, e)
        raise DatabaseUnavailableError(
            f"The database at '{db_path}' cannot be opened right now. It is most likely "
            "being written by another process (for example a `slopify ingest-*` or "
            "`slopify pipeline` run). Wait for that to finish, then try again."
        ) from e
    except Exception as e:
        logger.error("Failed to connect to DuckDB database: %s", e)
        raise
    # DEBUG, not INFO: every callback opens a connection, so at INFO this line
    # was most of the log.
    logger.debug("Connected to DuckDB database at %s", db_path)
    return conn


@contextmanager
def db_cursor() -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a read-only DuckDB connection and always close it.

    Replaces the hand-written `con = get_db_connection()` / `try` /
    `finally: con.close()` block that appeared ~15 times in the callbacks.
    Several of those opened the connection inside the `try`, so a failure to
    connect reached the `finally` with the name unbound and raised NameError
    on top of the real error.

    Yields:
        An open connection, closed when the block exits.
    """
    con = get_db_connection()
    try:
        yield con
    finally:
        with contextlib.suppress(Exception):
            con.close()
