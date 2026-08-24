import tempfile
import unittest
from pathlib import Path

from app import database
from app.config import Settings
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
                conn.close()
            finally:
                database.DB = original_db

        self.assertEqual(mode.lower(), "wal")
        self.assertEqual(timeout, 30000)
        self.assertIn("progresso", columns)
        self.assertIn("audio_hash", columns)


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
