"""Transcrição resiliente: OpenAI Whisper API e Gemini como fallback."""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from app.config import settings


TIMEOUT_GEMINI = 300
TIMEOUT_UPLOAD = 300
TIMEOUT_FFMPEG = 600
SKIP_COMPRESSION_BELOW_MB = 2.0
OPENAI_MAX_MB = 24.0
OPENAI_CHUNK_SECONDS = 30 * 60


def _achar_ffmpeg() -> Optional[str]:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _preparar_chunks_openai(audio_path: str, tmpdir: str) -> list[str]:
    """Converte arquivos grandes em trechos MP3 sempre abaixo do limite da API."""
    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    if size_mb <= OPENAI_MAX_MB:
        return [audio_path]

    ffmpeg_exe = _achar_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError(
            "O áudio excede 24 MB e o ffmpeg não está disponível para dividi-lo."
        )

    output_pattern = str(Path(tmpdir) / "chunk_%03d.mp3")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        audio_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "32k",
        "-f",
        "segment",
        "-segment_time",
        str(OPENAI_CHUNK_SECONDS),
        "-reset_timestamps",
        "1",
        output_pattern,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_FFMPEG,
    )
    chunks = sorted(str(p) for p in Path(tmpdir).glob("chunk_*.mp3"))
    if proc.returncode != 0 or not chunks:
        detalhe = (proc.stderr or "falha desconhecida")[-300:]
        raise RuntimeError(f"Não foi possível preparar o áudio: {detalhe}")

    oversized = [p for p in chunks if os.path.getsize(p) / 1024 / 1024 > OPENAI_MAX_MB]
    if oversized:
        raise RuntimeError("Um trecho de áudio permaneceu acima de 24 MB após a conversão.")
    return chunks


def _transcrever_openai(audio_path: str) -> str:
    """Transcreve pela OpenAI, dividindo automaticamente aulas longas."""
    from openai import DefaultHttpxClient, OpenAI

    client = OpenAI(
        api_key=settings.openai_api_key,
        timeout=180,
        max_retries=2,
        http_client=DefaultHttpxClient(trust_env=False),
    )
    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    print(f"[OpenAI] Arquivo {size_mb:.1f}MB")

    try:
        with tempfile.TemporaryDirectory(prefix="studyai_openai_") as tmpdir:
            chunks = _preparar_chunks_openai(audio_path, tmpdir)
            textos = []
            for indice, chunk in enumerate(chunks, start=1):
                print(f"[OpenAI] Transcrevendo trecho {indice}/{len(chunks)}...")
                result = None
                ultimo_erro = None
                modelos = dict.fromkeys(
                    (settings.openai_transcription_model, "whisper-1")
                )
                for model_name in modelos:
                    try:
                        with open(chunk, "rb") as arquivo:
                            parametros = {
                                "model": model_name,
                                "file": arquivo,
                                "prompt": (
                                    "Aula acadêmica em português brasileiro com terminologia "
                                    "técnica, medicamentos, doses, siglas e valores numéricos."
                                ),
                                "response_format": "text",
                            }
                            if model_name == "whisper-1":
                                parametros.update(language="pt", temperature=0)
                            else:
                                parametros.update(languages=["pt"])
                            result = client.audio.transcriptions.create(**parametros)
                        break
                    except Exception as exc:
                        ultimo_erro = exc
                        print(f"[OpenAI] {model_name} falhou: {exc}")
                if result is None:
                    raise RuntimeError(
                        f"Todos os modelos OpenAI falharam no trecho {indice}: {ultimo_erro}"
                    )
                texto = (result or "").strip()
                if texto:
                    textos.append(texto)
    finally:
        client.close()

    return "\n\n".join(textos).strip()


def _compactar_para_gemini(audio_path: str, output_dir: str) -> str:
    """Reduz apenas o tamanho do upload, sem acelerar ou deformar a fala."""
    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    if size_mb < SKIP_COMPRESSION_BELOW_MB:
        return audio_path

    ffmpeg_exe = _achar_ffmpeg()
    if not ffmpeg_exe:
        return audio_path

    output_path = str(Path(output_dir) / "gemini_audio.opus")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-i",
        audio_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libopus",
        "-b:a",
        "24k",
        "-application",
        "voip",
        "-vbr",
        "on",
        output_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_FFMPEG,
        )
        if proc.returncode == 0 and os.path.getsize(output_path) > 1000:
            return output_path
        print(f"[Gemini] Compactação ignorada: {(proc.stderr or '')[-200:]}")
    except Exception as exc:
        print(f"[Gemini] Compactação falhou: {exc}")
    return audio_path


def _state_name(audio_file) -> str:
    state = getattr(audio_file, "state", None)
    return getattr(state, "name", str(state or "")).upper().split(".")[-1]


def _aguardar_upload_pronto(client: genai.Client, audio_file):
    start = time.time()
    while _state_name(audio_file) == "PROCESSING":
        elapsed = time.time() - start
        if elapsed > TIMEOUT_UPLOAD:
            raise RuntimeError(f"O Gemini não processou o upload em {TIMEOUT_UPLOAD}s.")
        time.sleep(2)
        audio_file = client.files.get(name=audio_file.name)

    state = _state_name(audio_file)
    if state != "ACTIVE":
        raise RuntimeError(f"Upload do Gemini terminou no estado {state or 'desconhecido'}.")
    return audio_file


def _transcrever_gemini(audio_path: str) -> str:
    """Transcreve pelo Gemini Files API usando o SDK atual."""
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY não configurada no ambiente do servidor.")

    prompt = (
        "Você é um transcritor especializado em aulas acadêmicas em português brasileiro. "
        "Transcreva completamente este áudio, sem resumir. Retorne apenas a transcrição. "
        "Use [inaudível] somente quando necessário, preserve termos técnicos, medicamentos, "
        "doses, siglas e valores numéricos, e separe o texto em parágrafos curtos."
    )

    with tempfile.TemporaryDirectory(prefix="studyai_gemini_") as tmpdir:
        arquivo_envio = _compactar_para_gemini(audio_path, tmpdir)
        original_mb = os.path.getsize(audio_path) / 1024 / 1024
        envio_mb = os.path.getsize(arquivo_envio) / 1024 / 1024
        print(f"[Gemini] Upload {original_mb:.1f}MB -> {envio_mb:.1f}MB")

        with genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=TIMEOUT_GEMINI * 1000),
        ) as client:
            audio_file = None
            try:
                audio_file = client.files.upload(file=arquivo_envio)
                audio_file = _aguardar_upload_pronto(client, audio_file)

                ultimo_erro = None
                for model_name in (settings.gemini_model, settings.gemini_fallback_model):
                    try:
                        print(f"[Gemini] Tentando {model_name}...")
                        response = client.models.generate_content(
                            model=model_name,
                            contents=[prompt, audio_file],
                            config=types.GenerateContentConfig(
                                temperature=0,
                                max_output_tokens=32000,
                            ),
                        )
                        texto = (response.text or "").strip()
                        if len(texto) >= 30:
                            return texto
                        ultimo_erro = RuntimeError(
                            f"{model_name} retornou apenas {len(texto)} caracteres."
                        )
                    except Exception as exc:
                        ultimo_erro = exc
                        print(f"[Gemini] {model_name} falhou: {type(exc).__name__}: {exc}")
                raise RuntimeError(f"Todos os modelos Gemini falharam: {ultimo_erro}")
            finally:
                if audio_file is not None and getattr(audio_file, "name", None):
                    try:
                        client.files.delete(name=audio_file.name)
                    except Exception:
                        pass


def transcrever(audio_path: str) -> str:
    """Executa OpenAI primeiro e usa Gemini como fallback independente."""
    if not audio_path or not Path(audio_path).is_file():
        raise RuntimeError("Arquivo de áudio não encontrado no servidor.")
    if not settings.openai_api_key and not settings.gemini_api_key:
        raise RuntimeError(
            "Nenhum provedor de transcrição está configurado. Defina OPENAI_API_KEY "
            "ou GEMINI_API_KEY no Render."
        )

    inicio = time.time()
    erros = []
    if settings.openai_api_key:
        try:
            texto = _transcrever_openai(audio_path)
            if len(texto) >= 30:
                print(f"[Transcrição] OpenAI OK em {time.time() - inicio:.1f}s")
                return texto
            erros.append(f"OpenAI retornou texto curto ({len(texto)} caracteres)")
        except Exception as exc:
            erros.append(f"OpenAI: {type(exc).__name__}: {exc}")
            print(f"[Transcrição] OpenAI falhou: {exc}")

    if settings.gemini_api_key:
        try:
            texto = _transcrever_gemini(audio_path)
            print(f"[Transcrição] Gemini OK em {time.time() - inicio:.1f}s")
            return texto
        except Exception as exc:
            erros.append(f"Gemini: {type(exc).__name__}: {exc}")

    detalhe = " | ".join(erros) or "nenhum provedor disponível"
    raise RuntimeError(f"Não foi possível transcrever o áudio. {detalhe}"[:1000])
