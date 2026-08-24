"""Executor central dos trabalhos longos do StudyAI.

O Render mantém um processo web ativo, portanto um executor em memória é
adequado para esta versão do produto. O banco continua sendo a fonte de
verdade: no próximo startup, trabalhos interrompidos são reenfileirados.
"""
from concurrent.futures import Future, ThreadPoolExecutor
import threading

from app.config import settings


_executor = ThreadPoolExecutor(
    max_workers=max(1, settings.job_workers),
    thread_name_prefix="studyai-job",
)
_lock = threading.Lock()
_active_aulas: set[int] = set()
_active_sessoes: set[int] = set()


def _submit_once(active: set[int], item_id: int, fn) -> Future | None:
    with _lock:
        if item_id in active:
            return None
        active.add(item_id)

    def _run():
        try:
            fn()
        finally:
            with _lock:
                active.discard(item_id)

    try:
        return _executor.submit(_run)
    except Exception:
        with _lock:
            active.discard(item_id)
        raise


def submit_aula(aula_id: int, cached_aula_id: int | None = None) -> Future | None:
    """Enfileira uma aula, ignorando submissões duplicadas no mesmo processo."""
    from app.services.pipeline import processar_aula

    return _submit_once(
        _active_aulas,
        aula_id,
        lambda: processar_aula(aula_id, cached_aula_id),
    )


def submit_sessao(sessao_id: int) -> Future | None:
    """Enfileira a compilação de uma sessão uma única vez."""
    from app.services.compilar_sessao import compilar_sessao

    return _submit_once(
        _active_sessoes,
        sessao_id,
        lambda: compilar_sessao(sessao_id),
    )


def snapshot() -> dict[str, int]:
    with _lock:
        return {
            "aulas_ativas": len(_active_aulas),
            "sessoes_ativas": len(_active_sessoes),
            "workers": max(1, settings.job_workers),
        }


def shutdown() -> None:
    """Impede novos jobs durante o encerramento sem cancelar os já iniciados."""
    _executor.shutdown(wait=False, cancel_futures=False)
