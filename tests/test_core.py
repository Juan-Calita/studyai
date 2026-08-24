import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app import database
from app.config import Settings
from app.services import embeddings
from app.services.pipeline import _sanitizar_flashcards
from app.services.transcription import _preparar_chunks_openai, _state_name


class DatabaseTests(unittest.TestCase):
    def test_data_paths_follow_data_dir(self):
        settings = Settings(
            _env_file=None,
            data_dir="/tmp/studyai-custom-data",
        )

        self.assertEqual(
            settings.upload_dir,
            Path("/tmp/studyai-custom-data/uploads"),
        )
        self.assertEqual(
            settings.db_path,
            Path("/tmp/studyai-custom-data/studyai.db"),
        )

    def test_database_uses_wal_and_contains_migrations(self):
        original_db = database.DB
        with tempfile.TemporaryDirectory() as tmpdir:
            database.DB = str(Path(tmpdir) / "studyai.db")
            try:
                database.init_db()
                conn = database.get_conn()
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
                columns = {
                    row[1] for row in conn.execute("PRAGMA table_info(aulas)")
                }
                indexes = {
                    row[1] for row in conn.execute("PRAGMA index_list(aulas)")
                }
                conn.close()
            finally:
                database.DB = original_db

        self.assertEqual(mode.lower(), "wal")
        self.assertEqual(timeout, 30000)
        self.assertIn("progresso", columns)
        self.assertIn("audio_hash", columns)
        self.assertIn("idx_aulas_sessao_status", indexes)
        self.assertIn("idx_aulas_audio_cache", indexes)


class ApiTests(unittest.TestCase):
    def test_polling_payloads_are_lightweight_and_slots_are_validated(self):
        original_db = database.DB
        from app.config import settings
        original_paths = {
            name: getattr(settings, name)
            for name in ("data_dir", "upload_dir", "pdf_dir", "anki_dir", "db_path")
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            settings.data_dir = root
            settings.upload_dir = root / "uploads"
            settings.pdf_dir = root / "pdfs"
            settings.anki_dir = root / "anki"
            settings.db_path = root / "studyai.db"
            for path in (settings.upload_dir, settings.pdf_dir, settings.anki_dir):
                path.mkdir(parents=True, exist_ok=True)
            database.DB = str(settings.db_path)

            from app.main import app, _limpar_audios_antigos

            try:
                with TestClient(app) as client:
                    conn = database.get_conn()
                    session_cursor = conn.execute(
                        """INSERT INTO sessoes (titulo, total_partes, status)
                           VALUES ('Sessão teste', 2, 'processando')"""
                    )
                    sessao_id = session_cursor.lastrowid
                    aula_cursor = conn.execute(
                        """INSERT INTO aulas
                           (titulo, sessao_id, numero_parte, status, progresso,
                            transcricao, resumo)
                           VALUES (?, ?, 1, 'gerando_resumo', 60, ?, ?)""",
                        ("Parte 1", sessao_id, "T" * 20_000, "R" * 5_000),
                    )
                    aula_id = aula_cursor.lastrowid
                    conn.commit()
                    conn.close()

                    aula_status = client.get(f"/api/aulas/{aula_id}/status")
                    sessao_status = client.get(f"/api/sessoes/{sessao_id}/status")
                    full_aula = client.get(f"/api/aulas/{aula_id}")
                    config = client.get("/api/config")
                    duplicate = client.post(
                        "/api/aulas",
                        data={
                            "titulo": "Duplicada",
                            "sessao_id": sessao_id,
                            "numero_parte": 1,
                        },
                        files={"audio": ("parte.mp3", b"audio", "audio/mpeg")},
                    )
                    invalid_page = client.get("/api/aulas?limit=101")

                    self.assertEqual(aula_status.status_code, 200)
                    self.assertNotIn("transcricao", aula_status.json())
                    self.assertNotIn("flashcards", aula_status.json())
                    self.assertLess(len(aula_status.content), 1_000)
                    self.assertGreater(len(full_aula.content), 20_000)
                    self.assertEqual(full_aula.headers.get("content-encoding"), "gzip")
                    self.assertEqual(sessao_status.status_code, 200)
                    self.assertNotIn("transcricao", sessao_status.json())
                    self.assertIn("transcricao", full_aula.json())
                    self.assertEqual(config.json()["max_upload_mb"], settings.max_upload_mb)
                    self.assertEqual(duplicate.status_code, 409)
                    self.assertEqual(invalid_page.status_code, 422)
                    self.assertEqual(list(settings.upload_dir.iterdir()), [])

                    active_audio = settings.upload_dir / "active.mp3"
                    ready_audio = settings.upload_dir / "ready.mp3"
                    active_audio.write_bytes(b"active")
                    ready_audio.write_bytes(b"ready")
                    conn = database.get_conn()
                    conn.execute(
                        """UPDATE aulas SET audio_path=?,
                           criado_em=datetime('now', '-8 days') WHERE id=?""",
                        (str(active_audio), aula_id),
                    )
                    conn.execute(
                        """INSERT INTO aulas
                           (titulo, audio_path, status, criado_em)
                           VALUES (?, ?, 'pronto', datetime('now', '-8 days'))""",
                        ("Concluída", str(ready_audio)),
                    )
                    conn.commit()
                    conn.close()

                    _limpar_audios_antigos()
                    self.assertTrue(active_audio.exists())
                    self.assertFalse(ready_audio.exists())
            finally:
                database.DB = original_db
                for name, value in original_paths.items():
                    setattr(settings, name, value)


class PipelineTests(unittest.TestCase):
    def test_flashcards_are_normalized_and_deduplicated(self):
        cards = _sanitizar_flashcards([
            {
                "question": "Qual é o mecanismo fisiológico principal?",
                "answer": "A resposta explica o mecanismo com detalhes suficientes.",
            },
            {
                "pergunta": "  qual é o mecanismo fisiológico principal?  ",
                "resposta": "Duplicado que deve ser removido da lista final.",
            },
            {"pergunta": "curta", "resposta": "curta"},
        ])

        self.assertEqual(len(cards), 1)
        self.assertEqual(
            cards[0]["pergunta"],
            "Qual é o mecanismo fisiológico principal?",
        )


class EmbeddingTests(unittest.TestCase):
    def test_embed_batches_texts_in_one_provider_call(self):
        original_key = embeddings.settings.gemini_api_key
        embeddings.settings.gemini_api_key = "test-key"
        client = MagicMock()
        client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2]),
                SimpleNamespace(values=[0.3, 0.4]),
            ]
        )
        context = MagicMock()
        context.__enter__.return_value = client
        context.__exit__.return_value = False

        try:
            with patch.object(embeddings.genai, "Client", return_value=context):
                result = embeddings.embed(["texto 1", "texto 2"])
        finally:
            embeddings.settings.gemini_api_key = original_key

        self.assertEqual(result, [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(client.models.embed_content.call_count, 1)


class TranscriptionTests(unittest.TestCase):
    def test_small_audio_does_not_need_conversion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "aula.mp3"
            path.write_bytes(b"audio-de-teste")
            chunks = _preparar_chunks_openai(str(path), tmpdir)
        self.assertEqual(chunks, [str(path)])

    def test_file_state_is_normalized(self):
        class State:
            name = "ACTIVE"

        class File:
            state = State()

        self.assertEqual(_state_name(File()), "ACTIVE")


if __name__ == "__main__":
    unittest.main()
