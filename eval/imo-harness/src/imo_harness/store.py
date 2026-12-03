from __future__ import annotations

import fcntl
import json
import sqlite3
import zlib
from pathlib import Path

from .common import canonical, now, sha256


class RunStore:
    def __init__(self, root, run_id, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.root / "writer.lock").open("a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_file.close()
            raise RuntimeError("Another writer owns this run") from None
        self.run_id = run_id
        self.identity = identity
        self.db = sqlite3.connect(self.root / "state.sqlite3")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(
            "CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY,payload BLOB); CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,payload TEXT); CREATE TABLE IF NOT EXISTS artifacts(sha256 TEXT PRIMARY KEY,content TEXT);"
        )
        self.text_keys = {}
        self.text_values = {}
        saved = self.load()
        if saved and saved["identity"] != identity:
            self.close()
            raise ValueError("Run identity changed; choose a new output directory")

    def load(self):
        row = self.db.execute("SELECT payload FROM state WHERE id=1").fetchone()
        return self._unpack(json.loads(zlib.decompress(row[0]))) if row else None

    def _unpack(self, value):
        if isinstance(value, dict):
            if set(value) == {"$text"}:
                key = value["$text"]
                if key not in self.text_values:
                    row = self.db.execute(
                        "SELECT content FROM artifacts WHERE sha256=?", (key,)
                    ).fetchone()
                    if row is None or sha256(row[0]) != key:
                        raise ValueError("Corrupt checkpoint text artifact")
                    self.text_values[key] = row[0]
                    self.text_keys[row[0]] = key
                return self.text_values[key]
            return {k: self._unpack(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._unpack(v) for v in value]
        return value

    def _pack(self, value, new_texts):
        if isinstance(value, str) and len(value) > 512:
            key = self.text_keys.get(value)
            if key is None:
                key = sha256(value)
                self.text_keys[value] = key
                self.text_values[key] = value
                new_texts.append((key, value))
            return {"$text": key}
        if isinstance(value, dict):
            return {k: self._pack(v, new_texts) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._pack(v, new_texts) for v in value]
        return value

    def commit(self, state, events):
        state = {"identity": self.identity, **state}
        new_texts = []
        encoded = zlib.compress(canonical(self._pack(state, new_texts)).encode(), 1)
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO artifacts VALUES(?,?)", new_texts)
            self.db.execute("INSERT OR REPLACE INTO state VALUES(1,?)", (encoded,))
            for event in events:
                event = dict(event)
                if "proof" in event:
                    self.db.execute(
                        "INSERT OR IGNORE INTO artifacts VALUES(?,?)",
                        (event["proof_sha256"], event.pop("proof")),
                    )
                cursor = self.db.execute("INSERT INTO events(payload) VALUES(?)", ("{}",))
                seq = cursor.lastrowid
                row = {
                    "schema_version": 1,
                    "run_id": self.run_id,
                    "event_id": f"{self.run_id}:{seq}",
                    "seq": seq,
                    "time": now(),
                    **event,
                }
                self.db.execute("UPDATE events SET payload=? WHERE seq=?", (canonical(row), seq))

    def close(self):
        self.db.close()
        self.lock_file.close()
