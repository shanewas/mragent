"""Test-suite isolation.

Sets MRAGENT_DB_PATH to a per-process temp file so no test pollutes the
user's real ``~/.mragent/store.db`` (which would also pollute other test
runs in the same shell and create order-dependent flakes).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _isolate_db_path() -> None:
    if "MRAGENT_DB_PATH" in os.environ:
        return  # caller already set one
    tmp = Path(tempfile.gettempdir()) / "mragent-test.db"
    os.environ["MRAGENT_DB_PATH"] = str(tmp)


_isolate_db_path()