"""Embeddings semânticos usando o SDK atual do Gemini."""
from google import genai
from google.genai import types

from app.config import settings


def _embed_one(texto: str, prefixo: str) -> list[float]:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY não configurada no ambiente do servidor.")

    with genai.Client(api_key=settings.gemini_api_key) as client:
        result = client.models.embed_content(
            model=settings.embedding_model,
            contents=f"{prefixo}{texto}",
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
    if not result.embeddings or not result.embeddings[0].values:
        raise RuntimeError("O Gemini não retornou um embedding válido.")
    return list(result.embeddings[0].values)


def embed_one(texto: str) -> list[float]:
    return _embed_one(texto, "task: search result | query: ")


def embed(textos: list[str]) -> list[list[float]]:
    """Gera um lote inteiro em uma chamada, reduzindo latência e overhead."""
    if not textos:
        return []
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY não configurada no ambiente do servidor.")

    contents = [f"title: none | text: {texto}" for texto in textos]
    with genai.Client(api_key=settings.gemini_api_key) as client:
        result = client.models.embed_content(
            model=settings.embedding_model,
            contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )

    embeddings = [
        list(item.values)
        for item in (result.embeddings or [])
        if item.values
    ]
    if len(embeddings) != len(textos):
        raise RuntimeError(
            f"O Gemini retornou {len(embeddings)} embeddings para {len(textos)} textos."
        )
    return embeddings
