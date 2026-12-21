import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from filelock import FileLock, Timeout
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver


def checkpoint_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=[("researchmate.evidence", "Evidence")])


@contextmanager
def open_session_store(path: Path, thread_id: str):
    """Open the checkpoint database and reserve this thread for one CLI process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = path.parent / (path.name + ".locks")
    lock_dir.mkdir(exist_ok=True)
    lock_name = sha256(thread_id.encode("utf-8")).hexdigest()
    lock = FileLock(lock_dir / (lock_name + ".lock"), timeout=0)
    try:
        lock.acquire()
    except Timeout as error:
        raise RuntimeError("该会话正在另一个终端使用，请先退出那个会话。") from error

    try:
        with closing(sqlite3.connect(path, timeout=10, check_same_thread=False)) as connection:
            yield SqliteSaver(connection, serde=checkpoint_serializer())
    finally:
        lock.release()
