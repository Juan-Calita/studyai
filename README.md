# StudyAI

Aplicação FastAPI que transforma gravações de aulas em transcrição, resumo,
guia de estudos, flashcards, PDF e deck Anki.

## Arquitetura

- **Hospedagem:** Render Web Service com disco persistente.
- **Transcrição:** OpenAI Whisper API, com Gemini como fallback.
- **Conteúdo didático:** Gemini 2.5 Flash.
- **Persistência:** SQLite em `./data`.
- **Jobs:** fila interna limitada, com retomada automática após reinícios.

> Este backend não deve ser implantado como Vercel Function. Ele recebe arquivos
> grandes, executa trabalhos longos e grava dados em disco, características de
> um serviço persistente como o Render.

## Deploy no Render

1. Crie um **Blueprint** no Render apontando para este repositório. O arquivo
   `render.yaml` configura build, start command, disco e health check.
2. Cadastre as variáveis secretas solicitadas:

   - `GEMINI_API_KEY` — obrigatória para resumo, flashcards e fallback.
   - `OPENAI_API_KEY` — recomendada para a transcrição principal.

3. Use uma instância compatível com disco persistente. O serviço grava banco,
   uploads e exportações em `/opt/render/project/src/data`.
4. Depois do deploy, confira:

   - `GET /api/health` — processo, banco e jobs.
   - `GET /api/readiness` — credenciais e diretório gravável.

## Desenvolvimento local

Requer Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Acesse `http://localhost:8000`.

## Confiabilidade do processamento

- Aulas idênticas reutilizam a transcrição pelo hash SHA-256.
- Reprocessamentos reutilizam a transcrição salva e não reenviam o áudio.
- Arquivos acima de 24 MB são divididos automaticamente antes do Whisper.
- Se a OpenAI falhar, o áudio é enviado ao Gemini.
- Jobs duplicados são bloqueados no mesmo processo.
- Jobs interrompidos por restart são reenfileirados no startup.
- SQLite usa WAL e `busy_timeout` para sessões com partes paralelas.
- O polling usa respostas leves e carrega textos/flashcards apenas na conclusão.
- Respostas grandes da API e o frontend são comprimidos automaticamente com gzip.
- Índices cobrem consultas de status, cache, sessões e limpeza periódica.
- Embeddings em lote usam uma única chamada ao Gemini.
- Partes inválidas ou duplicadas são rejeitadas antes da gravação do arquivo.
- Erros dos dois provedores são preservados no campo `erro` da aula.

## Limitações conhecidas

A fila atual é interna ao processo e adequada para uma instância única. Para
escala horizontal ou uso institucional intenso, migre os jobs para um worker
durável, como Celery/Redis, e os arquivos para object storage.

Ao trocar o modelo de embeddings, é necessário recalcular os embeddings já
armazenados, pois espaços vetoriais de modelos diferentes não são compatíveis.

## Testes

```bash
python -m compileall -q app
python -m unittest discover -s tests -v
```
