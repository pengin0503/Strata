#!/usr/bin/env python3
"""Unit tests for tools/build_docs_packs.py."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import build_docs_packs as builder  # noqa: E402


class TestBuildDocsPacks(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_four_sources_and_pack_db_build(self) -> None:
        dd = self.tmp / "db.json"
        dd.write_text(json.dumps({"array/map": "<h1>Array.map</h1><script>x()</script><p>配列を変換します。</p>"}, ensure_ascii=False), encoding="utf-8")
        dd_docs = builder.parse_devdocs_json(dd, "javascript")
        self.assertEqual(len(dd_docs), 1)
        self.assertNotIn("x()", dd_docs[0]["body"])

        nf = self.tmp / "neoforge"
        nf.mkdir()
        (nf / "events.md").write_text("---\ntitle: EventBus Guide\n---\nRegister events on NeoForge.\n", encoding="utf-8")
        nf_docs = builder.parse_neoforge_markdown_dir(nf)
        self.assertEqual(nf_docs[0]["title"], "EventBus Guide")

        rw = self.tmp / "rimworld"
        rw.mkdir()
        (rw / "Items.xml").write_text(
            "<Defs><ThingDef><defName>MealFine</defName><label>豪華な食事</label><description>おいしい料理。</description></ThingDef></Defs>",
            encoding="utf-8",
        )
        rw_docs = builder.parse_rimworld_defs_dir(rw)
        self.assertEqual(rw_docs[0]["title"], "豪華な食事 (MealFine)")

        rocm = self.tmp / "rocm"
        rocm.mkdir()
        (rocm / "hip.rst").write_text("HIP Stream API\n==============\nhipStreamCreate creates an async stream.\n", encoding="utf-8")
        rocm_docs = builder.parse_rocm_docs_dir(rocm)
        self.assertEqual(rocm_docs[0]["title"], "HIP Stream API")

        out_db = self.tmp / "combined.pack.db"
        summary = builder.build_pack_db(dd_docs + nf_docs + rw_docs + rocm_docs, out_db)
        self.assertEqual(summary["doc_count"], 4)
        self.assertTrue(out_db.is_file())

        conn = sqlite3.connect(f"file:{out_db.as_posix()}?mode=ro&immutable=1", uri=True)
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
            self.assertEqual(cnt, 4)
            if summary["fts5_enabled"]:
                hits = conn.execute("SELECT doc_id FROM docs_fts WHERE docs_fts MATCH 'hipStreamCreate'").fetchall()
                self.assertEqual(len(hits), 1)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
