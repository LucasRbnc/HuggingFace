# HuggingFace RAG API

Passo a passo mínimo para subir a API localmente.

## 1. Criar e ativar o ambiente virtual

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2. Instalar dependências

```powershell
pip install -r requirements.txt
```

## 3. Executar o servidor FastAPI

```powershell
uvicorn app:app --reload
```

## 4. Exemplos de requisições

Adicionar conhecimento:

```powershell
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d '{"text": "Seu conteúdo aqui"}'
```

Fazer uma pergunta:

```powershell
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "Sua pergunta"}'
```
