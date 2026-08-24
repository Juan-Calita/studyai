import hashlib
import uuid
import threading
import urllib.parse
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import init_db, get_conn
from app.jobs import shutdown as shutdown_jobs
from app.jobs import snapshot as jobs_snapshot
from app.jobs import submit_aula, submit_sessao


_cleanup_stop = threading.Event()
_cleanup_thread: threading.Thread | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _recuperar_jobs_interrompidos()
    _agendar_limpeza_audios()
    try:
        yield
    finally:
        _parar_limpeza_audios()
        shutdown_jobs()


app = FastAPI(title="StudyAI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


def _safe_filename(titulo: str, ext: str) -> str:
    """Sanitiza titulo para uso como nome de arquivo."""
    # Remove caracteres problematicos
    safe = "".join(c if c.isalnum() or c in " -_." else "_" for c in titulo)
    safe = safe.strip()[:100] or "aula"
    return f"{safe}.{ext}"


def _force_download_response(file_path: str, filename: str, media_type: str) -> FileResponse:
    """Forca download via Content-Disposition: attachment."""
    # RFC 5987: codifica o filename pra suportar acentos/UTF-8
    encoded = urllib.parse.quote(filename)
    return FileResponse(
        file_path,
        media_type=media_type,
        filename=filename,
        headers={
            "Content-Disposition": f"attachment; filename=\"{filename}\"; filename*=UTF-8''{encoded}",
            "X-Content-Type-Options": "nosniff",
        }
    )


def _recuperar_jobs_interrompidos():
    """Retoma imediatamente trabalhos cuja thread foi perdida em um restart."""
    conn = get_conn()
    try:
        travadas = conn.execute(
            """SELECT id FROM aulas
               WHERE status NOT IN ('pronto', 'erro')"""
        ).fetchall()
        for row in travadas:
            conn.execute(
                "UPDATE aulas SET status='processando', erro=NULL WHERE id=?",
                (row["id"],),
            )
        conn.commit()

        sessoes_interrompidas = conn.execute(
            """SELECT s.id
               FROM sessoes s
               WHERE s.status NOT IN ('pronto', 'erro')
                 AND (SELECT COUNT(*) FROM aulas a
                      WHERE a.sessao_id=s.id AND a.status='pronto') >= s.total_partes"""
        ).fetchall()
    finally:
        conn.close()

    for row in travadas:
        print(f"[Startup] Aula {row['id']} interrompida, reenfileirando...")
        submit_aula(row["id"])
    for row in sessoes_interrompidas:
        print(f"[Startup] Sessão {row['id']} interrompida, reenfileirando...")
        submit_sessao(row["id"])


def _agendar_limpeza_audios():
    """Inicia uma única rotina de limpeza, encerrada junto com a aplicação."""
    global _cleanup_thread
    if _cleanup_thread is not None and _cleanup_thread.is_alive():
        return
    _cleanup_stop.clear()

    def _loop():
        while not _cleanup_stop.is_set():
            try:
                _limpar_audios_antigos()
                _limpar_pdfs_anki_antigos()
            except Exception as exc:
                print(f"[Limpeza] Ciclo falhou: {exc}")
            if _cleanup_stop.wait(6 * 3600):
                break

    _cleanup_thread = threading.Thread(
        target=_loop,
        daemon=True,
        name="studyai-cleanup",
    )
    _cleanup_thread.start()


def _parar_limpeza_audios():
    global _cleanup_thread
    _cleanup_stop.set()
    if _cleanup_thread is not None:
        _cleanup_thread.join(timeout=2)
    _cleanup_thread = None


def _validar_parte_sessao(sessao_id: int | None, numero_parte: int) -> None:
    """Valida a posição antes de receber e gravar um arquivo potencialmente grande."""
    if sessao_id is None:
        return

    conn = get_conn()
    try:
        sessao = conn.execute(
            "SELECT total_partes, status FROM sessoes WHERE id=?",
            (sessao_id,),
        ).fetchone()
        if not sessao:
            raise HTTPException(404, detail="Sessão não encontrada.")
        if sessao["status"] == "pronto":
            raise HTTPException(409, detail="Esta sessão já foi concluída.")
        if numero_parte < 1 or numero_parte > sessao["total_partes"]:
            raise HTTPException(
                400,
                detail=f"numero_parte deve estar entre 1 e {sessao['total_partes']}.",
            )
        existente = conn.execute(
            "SELECT id FROM aulas WHERE sessao_id=? AND numero_parte=? LIMIT 1",
            (sessao_id, numero_parte),
        ).fetchone()
        if existente:
            raise HTTPException(
                409,
                detail=f"A parte {numero_parte} já foi enviada para esta sessão.",
            )
    finally:
        conn.close()

def _limpar_audios_antigos():
    """Apaga arquivos de audio com mais de 7 dias, mantendo transcricao no banco."""
    conn = get_conn()
    try:
        antigas = conn.execute(
            """SELECT id, audio_path FROM aulas
               WHERE audio_path IS NOT NULL
               AND status='pronto'
               AND criado_em < datetime('now', '-7 days')"""
        ).fetchall()
        removidos = 0
        for row in antigas:
            p = Path(row["audio_path"])
            if p.exists():
                try:
                    p.unlink()
                    removidos += 1
                except Exception as e:
                    print(f"[Limpeza] Erro ao remover {p}: {e}")
            conn.execute("UPDATE aulas SET audio_path=NULL WHERE id=?", (row["id"],))
        conn.commit()
        if removidos:
            print(f"[Limpeza] {removidos} audio(s) removido(s)")
    finally:
        conn.close()


def _limpar_pdfs_anki_antigos():
    """Apaga PDFs e Anki com mais de 30 dias para liberar espaço no disco."""
    conn = get_conn()
    try:
        antigas = conn.execute(
            """SELECT id, pdf_path, anki_path FROM aulas
               WHERE status='pronto'
               AND criado_em < datetime('now', '-30 days')
               AND (pdf_path IS NOT NULL OR anki_path IS NOT NULL)"""
        ).fetchall()
        removidos = 0
        for row in antigas:
            for col, field in (("pdf_path", row["pdf_path"]), ("anki_path", row["anki_path"])):
                if field:
                    p = Path(field)
                    if p.exists():
                        try:
                            p.unlink()
                            removidos += 1
                        except Exception as e:
                            print(f"[Limpeza] Erro ao remover {p}: {e}")
            conn.execute(
                "UPDATE aulas SET pdf_path=NULL, anki_path=NULL WHERE id=?", (row["id"],)
            )
        conn.commit()
        # Faz o mesmo para sessoes
        antigas_s = conn.execute(
            """SELECT id, pdf_path, anki_path FROM sessoes
               WHERE status='pronto'
               AND criado_em < datetime('now', '-30 days')
               AND (pdf_path IS NOT NULL OR anki_path IS NOT NULL)"""
        ).fetchall()
        for row in antigas_s:
            for field in (row["pdf_path"], row["anki_path"]):
                if field:
                    p = Path(field)
                    if p.exists():
                        try:
                            p.unlink()
                            removidos += 1
                        except Exception:
                            pass
            conn.execute(
                "UPDATE sessoes SET pdf_path=NULL, anki_path=NULL WHERE id=?", (row["id"],)
            )
        conn.commit()
        if removidos:
            print(f"[Limpeza] {removidos} PDF/Anki antigo(s) removido(s)")
    finally:
        conn.close()


SUPPORTED_AUDIO_EXTENSIONS = {
    ".aac", ".flac", ".m4a", ".mp3", ".mp4", ".mpeg",
    ".ogg", ".opus", ".wav", ".webm",
}


@app.post("/api/aulas")
def upload_aula(
    titulo: str = Form(...),
    audio: UploadFile = File(...),
    sessao_id: int = Form(None),
    numero_parte: int = Form(1),
):
    titulo = titulo.strip()[:200]
    if not titulo:
        raise HTTPException(400, detail="Informe um título para a aula.")

    _validar_parte_sessao(sessao_id, numero_parte)

    ext = Path(audio.filename or "").suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        formatos = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise HTTPException(400, detail=f"Formato de áudio não suportado. Use: {formatos}")
    audio_path = str(settings.upload_dir / f"{uuid.uuid4().hex}{ext}")

    # Salva arquivo, calcula hash SHA256 e valida tamanho em uma passagem
    hasher = hashlib.sha256()
    total_bytes = 0
    max_bytes = settings.max_upload_mb * 1024 * 1024
    with open(audio_path, "wb") as f:
        for chunk in iter(lambda: audio.file.read(65536), b""):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                f.close()
                Path(audio_path).unlink(missing_ok=True)
                raise HTTPException(
                    413,
                    detail=f"Arquivo muito grande. Limite: {settings.max_upload_mb}MB",
                )
            hasher.update(chunk)
            f.write(chunk)
    if total_bytes == 0:
        Path(audio_path).unlink(missing_ok=True)
        raise HTTPException(400, detail="O arquivo de áudio está vazio.")
    audio_hash = hasher.hexdigest()

    conn = get_conn()
    try:
        # Cache: se já existe transcrição para este áudio, reutiliza.
        cached = conn.execute(
            """SELECT id FROM aulas
               WHERE audio_hash=? AND status='pronto' AND transcricao IS NOT NULL
               ORDER BY id DESC LIMIT 1""",
            (audio_hash,),
        ).fetchone()

        cur = conn.execute(
            """INSERT INTO aulas
               (titulo, audio_path, status, sessao_id, numero_parte, audio_hash)
               VALUES (?, ?, 'processando', ?, ?, ?)""",
            (titulo, audio_path, sessao_id, numero_parte, audio_hash),
        )
        aula_id = cur.lastrowid
        if sessao_id is not None:
            conn.execute(
                "UPDATE sessoes SET status='processando', erro=NULL WHERE id=?",
                (sessao_id,),
            )
        conn.commit()
    except HTTPException:
        raise
    except Exception:
        Path(audio_path).unlink(missing_ok=True)
        raise
    finally:
        conn.close()

    submit_aula(aula_id, cached["id"] if cached else None)

    return {"aula_id": aula_id, "status": "processando"}


# ────────────────────────────── SESSÕES ──────────────────────────────

@app.post("/api/sessoes")
def criar_sessao(titulo: str = Form(...), total_partes: int = Form(...)):
    titulo = titulo.strip()[:200]
    if not titulo:
        raise HTTPException(400, "Informe um título para a sessão")
    if total_partes < 2 or total_partes > 20:
        raise HTTPException(400, "total_partes deve ser entre 2 e 20")
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO sessoes (titulo, total_partes, status) VALUES (?, ?, 'aguardando')",
        (titulo, total_partes),
    )
    sessao_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"sessao_id": sessao_id, "status": "aguardando"}


@app.get("/api/sessoes/{sessao_id}")
def get_sessao(sessao_id: int):
    conn = get_conn()
    sessao = conn.execute("SELECT * FROM sessoes WHERE id=?", (sessao_id,)).fetchone()
    if not sessao:
        conn.close()
        raise HTTPException(404)

    partes = conn.execute(
        "SELECT id, titulo, numero_parte, status, erro FROM aulas WHERE sessao_id=? ORDER BY numero_parte ASC",
        (sessao_id,)
    ).fetchall()

    flashcards = conn.execute(
        "SELECT id, pergunta, resposta FROM flashcards WHERE sessao_id=?",
        (sessao_id,)
    ).fetchall()
    conn.close()

    return {
        "id": sessao["id"],
        "titulo": sessao["titulo"],
        "total_partes": sessao["total_partes"],
        "partes_prontas": sessao["partes_prontas"],
        "status": sessao["status"],
        "erro": sessao["erro"],
        "resumo": sessao["resumo"],
        "transcricao": sessao["transcricao"],
        "pdf_url": f"/api/sessoes/{sessao_id}/pdf" if sessao["pdf_path"] else None,
        "anki_url": f"/api/sessoes/{sessao_id}/anki" if sessao["anki_path"] else None,
        "partes": [
            {"id": p["id"], "numero_parte": p["numero_parte"], "status": p["status"], "erro": p["erro"]}
            for p in partes
        ],
        "flashcards": [
            {"id": fc["id"], "pergunta": fc["pergunta"], "resposta": fc["resposta"]}
            for fc in flashcards
        ],
    }


@app.get("/api/sessoes/{sessao_id}/status")
def get_sessao_status(sessao_id: int):
    """Payload enxuto para polling; não repete textos e flashcards pesados."""
    conn = get_conn()
    try:
        sessao = conn.execute(
            """SELECT id, titulo, total_partes, partes_prontas, status, erro
               FROM sessoes WHERE id=?""",
            (sessao_id,),
        ).fetchone()
        if not sessao:
            raise HTTPException(404)
        partes = conn.execute(
            """SELECT id, numero_parte, status, erro
               FROM aulas WHERE sessao_id=? ORDER BY numero_parte ASC""",
            (sessao_id,),
        ).fetchall()
        return {
            "id": sessao["id"],
            "titulo": sessao["titulo"],
            "total_partes": sessao["total_partes"],
            "partes_prontas": sessao["partes_prontas"],
            "status": sessao["status"],
            "erro": sessao["erro"],
            "partes": [dict(parte) for parte in partes],
        }
    finally:
        conn.close()


@app.post("/api/sessoes/{sessao_id}/compilar")
def compilar_sessao_manual(sessao_id: int):
    conn = get_conn()
    try:
        sessao = conn.execute(
            "SELECT * FROM sessoes WHERE id=?", (sessao_id,)
        ).fetchone()
        prontas = conn.execute(
            """SELECT COUNT(*) FROM aulas
               WHERE sessao_id=? AND status='pronto'""",
            (sessao_id,),
        ).fetchone()[0] if sessao else 0
    finally:
        conn.close()
    if not sessao:
        raise HTTPException(404)
    if sessao["status"] in ("compilando", "gerando_resumo", "gerando_arquivos", "pronto"):
        return {"message": "Compilação já em andamento ou concluída", "status": sessao["status"]}
    if prontas < sessao["total_partes"]:
        raise HTTPException(
            409,
            detail=f"Aguardando partes: {prontas}/{sessao['total_partes']} prontas.",
        )
    submit_sessao(sessao_id)
    return {"message": "Compilação iniciada", "status": "compilando"}


@app.get("/api/sessoes/{sessao_id}/pdf")
def download_sessao_pdf(sessao_id: int):
    conn = get_conn()
    row = conn.execute("SELECT titulo, pdf_path FROM sessoes WHERE id=?", (sessao_id,)).fetchone()
    conn.close()
    if not row or not row["pdf_path"] or not Path(row["pdf_path"]).is_file():
        raise HTTPException(404)
    filename = _safe_filename(row["titulo"], "pdf")
    return _force_download_response(row["pdf_path"], filename, "application/pdf")


@app.get("/api/sessoes/{sessao_id}/anki")
def download_sessao_anki(sessao_id: int):
    conn = get_conn()
    row = conn.execute("SELECT titulo, anki_path FROM sessoes WHERE id=?", (sessao_id,)).fetchone()
    conn.close()
    if not row or not row["anki_path"] or not Path(row["anki_path"]).is_file():
        raise HTTPException(404)
    filename = _safe_filename(row["titulo"], "apkg")
    return _force_download_response(row["anki_path"], filename, "application/octet-stream")


@app.get("/api/health")
def health():
    """Liveness: confirma que o processo HTTP e o banco estão respondendo."""
    database_ok = False
    conn = None
    try:
        conn = get_conn()
        conn.execute("SELECT 1").fetchone()
        database_ok = True
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()
    return {
        "status": "ok" if database_ok else "degraded",
        "database": database_ok,
        "jobs": jobs_snapshot(),
    }


@app.get("/api/config")
def public_config():
    """Configuração operacional pública usada para manter o frontend consistente."""
    return {
        "max_upload_mb": settings.max_upload_mb,
        "audio_extensions": sorted(SUPPORTED_AUDIO_EXTENSIONS),
    }


@app.get("/api/readiness")
def readiness():
    """Readiness para o Render, sem revelar valores de credenciais."""
    checks = {
        "gemini_configurado": bool(settings.gemini_api_key),
        "provedor_transcricao": bool(
            settings.openai_api_key or settings.gemini_api_key
        ),
        "data_dir_gravavel": os.access(settings.data_dir, os.W_OK),
    }
    ready = all(checks.values())
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )


@app.get("/api/aulas")
def listar_aulas(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Lista aulas recentes, excluindo partes de sessao."""
    conn = get_conn()
    rows = conn.execute(
        """SELECT id, titulo, status, progresso, criado_em, erro,
                  pdf_path, anki_path, sessao_id
           FROM aulas
           WHERE sessao_id IS NULL
           ORDER BY id DESC
           LIMIT ? OFFSET ?""",
        (limit, offset),
    ).fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "titulo": r["titulo"],
            "status": r["status"],
            "progresso": r["progresso"] or 0,
            "criado_em": r["criado_em"],
            "erro": r["erro"],
            "pdf_url": f"/api/aulas/{r['id']}/pdf" if r["pdf_path"] else None,
            "anki_url": f"/api/aulas/{r['id']}/anki" if r["anki_path"] else None,
        }
        for r in rows
    ]


@app.get("/api/aulas/{aula_id}")
def get_aula(aula_id: int):
    conn = get_conn()
    row = conn.execute("SELECT * FROM aulas WHERE id = ?", (aula_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404)

    flashcards = conn.execute(
        "SELECT id, pergunta, resposta FROM flashcards WHERE aula_id = ?", (aula_id,)
    ).fetchall()
    conn.close()

    return {
        "id": row["id"],
        "titulo": row["titulo"],
        "status": row["status"],
        "progresso": row["progresso"] if row["progresso"] is not None else 0,
        "erro": row["erro"],
        "resumo": row["resumo"],
        "transcricao": row["transcricao"],
        "pdf_url": f"/api/aulas/{aula_id}/pdf" if row["pdf_path"] else None,
        "anki_url": f"/api/aulas/{aula_id}/anki" if row["anki_path"] else None,
        "flashcards": [
            {"id": fc["id"], "pergunta": fc["pergunta"], "resposta": fc["resposta"]}
            for fc in flashcards
        ],
    }


@app.get("/api/aulas/{aula_id}/status")
def get_aula_status(aula_id: int):
    """Payload enxuto para polling durante trabalhos longos."""
    conn = get_conn()
    try:
        row = conn.execute(
            """SELECT id, titulo, status, progresso, erro
               FROM aulas WHERE id=?""",
            (aula_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404)
        return {
            "id": row["id"],
            "titulo": row["titulo"],
            "status": row["status"],
            "progresso": row["progresso"] or 0,
            "erro": row["erro"],
        }
    finally:
        conn.close()


@app.post("/api/aulas/{aula_id}/reprocessar")
def reprocessar_aula(aula_id: int):
    conn = get_conn()
    row = conn.execute("SELECT * FROM aulas WHERE id=?", (aula_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404)
    if row["status"] not in ("pronto", "erro"):
        return {"message": "Já em processamento", "status": row["status"]}
    possui_audio = bool(row["audio_path"] and Path(row["audio_path"]).exists())
    if not possui_audio and not (row["transcricao"] or "").strip():
        raise HTTPException(
            400,
            detail="Não há áudio nem transcrição salva para reprocessar.",
        )
    conn = get_conn()
    conn.execute(
        "UPDATE aulas SET status='processando', erro=NULL, resumo=NULL, progresso=0 WHERE id=?",
        (aula_id,)
    )
    if row["sessao_id"]:
        conn.execute(
            "UPDATE sessoes SET status='processando', erro=NULL WHERE id=?",
            (row["sessao_id"],),
        )
    conn.execute("DELETE FROM flashcards WHERE aula_id=?", (aula_id,))
    conn.commit()
    conn.close()
    submit_aula(aula_id)
    return {"message": "Reprocessamento iniciado", "status": "processando"}


@app.get("/api/aulas/{aula_id}/pdf")
def download_pdf(aula_id: int):
    conn = get_conn()
    row = conn.execute("SELECT titulo, pdf_path FROM aulas WHERE id = ?", (aula_id,)).fetchone()
    conn.close()
    if not row or not row["pdf_path"] or not Path(row["pdf_path"]).is_file():
        raise HTTPException(404)
    filename = _safe_filename(row["titulo"], "pdf")
    return _force_download_response(row["pdf_path"], filename, "application/pdf")


@app.get("/api/aulas/{aula_id}/anki")
def download_anki(aula_id: int):
    conn = get_conn()
    row = conn.execute("SELECT titulo, anki_path FROM aulas WHERE id = ?", (aula_id,)).fetchone()
    conn.close()
    if not row or not row["anki_path"] or not Path(row["anki_path"]).is_file():
        raise HTTPException(404)
    filename = _safe_filename(row["titulo"], "apkg")
    return _force_download_response(row["anki_path"], filename, "application/octet-stream")


@app.get("/")
def home():
    return FileResponse("app/static/index.html")
