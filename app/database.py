import sqlite3
from app.config import settings

DB = str(settings.db_path)


def get_conn():
    # Sessões podem processar várias partes em paralelo. O timeout e WAL evitam
    # falhas transitórias de "database is locked" durante essas gravações.
    conn = sqlite3.connect(DB, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_conn()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessoes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titulo TEXT NOT NULL,
            total_partes INTEGER NOT NULL DEFAULT 1,
            partes_prontas INTEGER NOT NULL DEFAULT 0,
            status TEXT DEFAULT 'processando',
            pdf_path TEXT,
            anki_path TEXT,
            resumo TEXT,
            transcricao TEXT,
            erro TEXT,
            criado_em DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS aulas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titulo TEXT NOT NULL,
            audio_path TEXT,
            pdf_path TEXT,
            anki_path TEXT,
            transcricao TEXT,
            resumo TEXT,
            embedding TEXT,
            status TEXT DEFAULT 'processando',
            erro TEXT,
            sessao_id INTEGER REFERENCES sessoes(id),
            numero_parte INTEGER DEFAULT 1,
            criado_em DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS flashcards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            aula_id INTEGER REFERENCES aulas(id),
            sessao_id INTEGER REFERENCES sessoes(id),
            pergunta TEXT NOT NULL,
            resposta TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS questoes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            enunciado TEXT NOT NULL,
            alternativas TEXT,
            gabarito TEXT,
            tema TEXT,
            embedding TEXT
        );
    """)
    # Migrations para banco existente
    _migrate(conn)
    _create_indexes(conn)
    conn.commit()
    conn.close()


def _migrate(conn):
    """Adiciona colunas novas em tabelas existentes sem recriar."""
    existing_aulas = {row[1] for row in conn.execute("PRAGMA table_info(aulas)")}
    if "sessao_id" not in existing_aulas:
        conn.execute("ALTER TABLE aulas ADD COLUMN sessao_id INTEGER REFERENCES sessoes(id)")
    if "numero_parte" not in existing_aulas:
        conn.execute("ALTER TABLE aulas ADD COLUMN numero_parte INTEGER DEFAULT 1")
    if "progresso" not in existing_aulas:
        conn.execute("ALTER TABLE aulas ADD COLUMN progresso INTEGER DEFAULT 0")
    if "audio_hash" not in existing_aulas:
        conn.execute("ALTER TABLE aulas ADD COLUMN audio_hash TEXT")

    existing_fc = {row[1] for row in conn.execute("PRAGMA table_info(flashcards)")}
    if "sessao_id" not in existing_fc:
        conn.execute("ALTER TABLE flashcards ADD COLUMN sessao_id INTEGER REFERENCES sessoes(id)")


def _create_indexes(conn):
    """Índices das consultas executadas no polling, cache e recuperação."""
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_aulas_sessao_id
            ON aulas(sessao_id, id DESC);
        CREATE INDEX IF NOT EXISTS idx_aulas_sessao_status
            ON aulas(sessao_id, status);
        CREATE INDEX IF NOT EXISTS idx_aulas_audio_cache
            ON aulas(audio_hash, status, id DESC);
        CREATE INDEX IF NOT EXISTS idx_aulas_cleanup
            ON aulas(status, criado_em);
        CREATE INDEX IF NOT EXISTS idx_sessoes_cleanup
            ON sessoes(status, criado_em);
        CREATE INDEX IF NOT EXISTS idx_flashcards_aula
            ON flashcards(aula_id);
        CREATE INDEX IF NOT EXISTS idx_flashcards_sessao
            ON flashcards(sessao_id);
    """)
