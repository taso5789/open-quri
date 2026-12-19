"""既存の索引を別の埋め込みで作り直す処理（reembed_index）のテスト"""

import sqlite3
from pathlib import Path

import pytest

from src.infrastructure.index_builder import ReembedError, build_index, reembed_index
from src.infrastructure.index_db import EmbeddingModel, connect_index, get_index_meta
from tests.conftest import FakeEmbedder

_OTHER_MODEL = EmbeddingModel(name="other-embedding", dimensions=8)


def _rows(path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


@pytest.fixture
async def source_index(materials_dir: Path, tmp_path: Path) -> Path:
    path = tmp_path / "source.sqlite"
    await build_index(materials_dir, path, FakeEmbedder())
    return path


class TestReembedIndex:
    async def test_教材とブロックとチャンクの本文はそのままで埋め込みモデルだけが変わる(
        self, source_index: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "output.sqlite"

        summary = await reembed_index(source_index, output, FakeEmbedder(_OTHER_MODEL))

        for table in ("courses", "lectures", "materials", "blocks"):
            sql = f"SELECT * FROM {table} ORDER BY rowid"  # noqa: S608
            assert _rows(output, sql) == _rows(source_index, sql)
        sql = "SELECT block_id, chunk_idx, chunk_text FROM chunks ORDER BY id"
        assert _rows(output, sql) == _rows(source_index, sql)
        conn = connect_index(output)
        assert get_index_meta(conn, "embedding_model") == "other-embedding"
        assert get_index_meta(conn, "embedding_dimensions") == "8"
        conn.close()
        (blob_size,) = _rows(output, "SELECT DISTINCT length(embedding) FROM chunks")
        assert blob_size == (8 * 4,)
        assert summary["chunks"] == len(_rows(source_index, "SELECT id FROM chunks"))

    async def test_小分けに埋め込み直しても進み具合を全チャンク数まで知らせる(
        self, source_index: Path, tmp_path: Path
    ) -> None:
        progress: list[tuple[int, int]] = []

        summary = await reembed_index(
            source_index,
            tmp_path / "output.sqlite",
            FakeEmbedder(_OTHER_MODEL),
            batch_size=2,
            on_progress=lambda done, total: progress.append((done, total)),
        )

        total = summary["chunks"]
        assert progress[-1] == (total, total)
        assert all(done <= total for done, _ in progress)
        assert len(progress) == -(-total // 2)

    async def test_元の索引は変わらない(self, source_index: Path, tmp_path: Path) -> None:
        before = source_index.read_bytes()

        await reembed_index(source_index, tmp_path / "output.sqlite", FakeEmbedder(_OTHER_MODEL))

        assert source_index.read_bytes() == before

    async def test_出力先が元の索引と同じなら作り直さない(self, source_index: Path) -> None:
        with pytest.raises(ReembedError, match="別のパス"):
            await reembed_index(source_index, source_index, FakeEmbedder(_OTHER_MODEL))

    async def test_スキーマの版が違う索引は作り直さない(self, tmp_path: Path) -> None:
        source = tmp_path / "old.sqlite"
        conn = sqlite3.connect(source)
        conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO index_meta VALUES ('schema_version', '1')")
        conn.commit()
        conn.close()

        with pytest.raises(ReembedError, match="スキーマの版"):
            await reembed_index(source, tmp_path / "output.sqlite", FakeEmbedder(_OTHER_MODEL))
