from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from typing import Dict, List

import faiss
import numpy as np
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuração inicial
# ---------------------------------------------------------------------------
load_dotenv()

LOCAL_MODEL = os.getenv("LOCAL_MODEL", "microsoft/DialoGPT-small")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CACHE_DIR = Path(os.getenv("KB_CACHE_DIR", "cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
INDEX_PATH = CACHE_DIR / "vector_index.faiss"
META_PATH = CACHE_DIR / "metadata.json"

SEED_CONTEXTS: List[str] = [
    (
        "FastAPI é um framework web moderno e performático para construir APIs em Python. "
        "Ele utiliza tipagem para gerar documentação automática e é baseado em ASGI, "
        "permitindo alta performance e validação automática de dados."
    ),
    (
        "A sigla DSM significa Desenvolvimento de software multiplataforma. "
        "É um curso de formação de ensino superior da FATEC Jacareí."
    ),
    (
        "Programação é o processo de escrever instruções lógicas para que computadores executem tarefas. "
        "Ela envolve planejar algoritmos, codificar em linguagens específicas e resolver problemas "
        "por meio de software."
    ),
]


class Ingest(BaseModel):
    text: str


class Ask(BaseModel):
    question: str


def simple_chunk_text(text: str, max_words: int = 150) -> List[str]:
    """Divide o texto em blocos menores para melhorar a recuperação."""
    text = text.replace("\r\n", "\n")
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: List[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) <= max_words:
            chunks.append(paragraph)
        else:
            for i in range(0, len(words), max_words):
                slice_words = words[i : i + max_words]
                if slice_words:
                    chunks.append(" ".join(slice_words))
    return chunks


# ---------------------------------------------------------------------------
# Modelos e indexação vetorial
# ---------------------------------------------------------------------------
embedder = SentenceTransformer(EMBED_MODEL_NAME)
embedding_dim = embedder.get_sentence_embedding_dimension()

index_lock = Lock()
index: faiss.Index = faiss.IndexFlatIP(embedding_dim)
documents: List[Dict[str, str]] = []


def _ensure_seed_documents() -> None:
    existing_texts = {doc["text"] for doc in documents}
    new_texts = [text for text in SEED_CONTEXTS if text not in existing_texts]
    if not new_texts:
        return

    embeddings = embedder.encode(new_texts, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    with index_lock:
        index.add(embeddings)
        documents.extend({"text": text} for text in new_texts)
        _persist_state()


def _persist_state() -> None:
    """Salva o índice vetorial e metadados em disco."""
    if index.ntotal:
        faiss.write_index(index, str(INDEX_PATH))
    elif INDEX_PATH.exists():
        INDEX_PATH.unlink()

    with META_PATH.open("w", encoding="utf-8") as meta_file:
        json.dump(documents, meta_file, ensure_ascii=False, indent=2)


def _rebuild_index() -> None:
    """Reconstrói o índice a partir dos documentos armazenados."""
    global index
    index = faiss.IndexFlatIP(embedding_dim)
    if not documents:
        if INDEX_PATH.exists():
            INDEX_PATH.unlink()
        return

    embeddings = embedder.encode(
        [doc["text"] for doc in documents],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))


def _load_state() -> None:
    """Carrega índice e metadados persistidos, se existirem."""
    global documents, index

    if META_PATH.exists():
        with META_PATH.open("r", encoding="utf-8") as meta_file:
            documents = json.load(meta_file)
    else:
        documents = []

    if INDEX_PATH.exists():
        try:
            index = faiss.read_index(str(INDEX_PATH))
        except Exception:
            _rebuild_index()
    else:
        index = faiss.IndexFlatIP(embedding_dim)

    if index.ntotal != len(documents):
        _rebuild_index()


_load_state()
_ensure_seed_documents()


# ---------------------------------------------------------------------------
# Modelo de linguagem
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Carregando modelo local {LOCAL_MODEL} em {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL)
model.to(DEVICE)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Modelo carregado com sucesso!")


# ---------------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------------
def _retrieve_contexts(question: str, top_k: int = 3) -> List[str]:
    with index_lock:
        if index.ntotal == 0:
            return []

        k = min(top_k, index.ntotal)
        query_vec = embedder.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        )
        distances, indices = index.search(query_vec, k)

        contexts: List[str] = []
        for idx in indices[0]:
            if 0 <= idx < len(documents):
                contexts.append(documents[idx]["text"])
        return contexts


def _build_prompt(question: str, contexts: List[str]) -> str:
    prompt = (
        "Você é um assistente especializado em responder usando exclusivamente o contexto "
        "disponível. Responda em português de forma clara, objetiva e sem inventar fatos."
    )
    if contexts:
        prompt += "\n\nContexto:\n"
        for ctx in contexts:
            prompt += f"- {ctx}\n"
    else:
        prompt += "\n\nContexto: Nenhuma informação relevante disponível."

    prompt += f"\n\nPergunta: {question}\nResposta:"
    return prompt


def _generate_answer(prompt: str) -> str:
    try:
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=600,
        )
        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=150,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_tokens = generated[0, input_ids.shape[1] :]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return answer.strip()
    except Exception as exc:  # pragma: no cover - fallback essencial
        print(f"Falha na geração do modelo: {exc}")
        return ""


def _fallback_answer(contexts: List[str], question: str) -> str:
    normalized_question = question.strip().lower()

    for ctx in contexts:
        candidate = ctx.strip()
        normalized_ctx = candidate.lower()
        if not candidate:
            continue
        if normalized_ctx == normalized_question:
            continue
        if normalized_ctx.startswith(normalized_question):
            # Evita frases que só repetem a pergunta antes da resposta real.
            candidate = candidate[len(question) :].strip()
            if not candidate:
                continue
        return f"Com base no contexto, {candidate}"
    return (
        "Ainda não tenho informações suficientes para responder. Adicione conteúdo "
        "com o endpoint /ingest e tente novamente."
    )


def _is_informative(answer: str, contexts: List[str], question: str) -> bool:
    text = answer.strip().lower()
    if len(text) < 10:
        return False

    # Palavras relevantes do contexto e pergunta
    keywords = set(
        word
        for chunk in contexts + [question]
        for word in chunk.lower().split()
        if len(word) > 3
    )
    if not keywords:
        return True

    overlap = sum(1 for word in text.split() if word in keywords)
    return overlap >= max(1, len(keywords) * 0.05)


def _clean_answer(answer: str, contexts: List[str], question: str) -> str:
    if not answer or not _is_informative(answer, contexts, question):
        answer = _fallback_answer(contexts, question)
    text = " ".join(answer.strip().split())
    if text and not text.endswith(('.', '!', '?')):
        text += '.'
    return text


# ---------------------------------------------------------------------------
# API FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(title="HuggingFace RAG API")


@app.post("/ingest")
def ingest(item: Ingest):
    chunks = simple_chunk_text(item.text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Nenhum conteúdo válido encontrado no texto enviado.")

    embeddings = embedder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    with index_lock:
        index.add(embeddings)
        documents.extend({"text": chunk} for chunk in chunks)
        _persist_state()

    return {
        "status": "added",
        "chunks_ingested": len(chunks),
        "total_chunks": len(documents),
    }


@app.post("/ask")
def ask(item: Ask):
    contexts = _retrieve_contexts(item.question, top_k=3)
    prompt = _build_prompt(item.question, contexts)
    answer = _generate_answer(prompt)
    answer = _clean_answer(answer, contexts, item.question)

    return {
        "answer": answer,
        "contexts": contexts,
        "model": LOCAL_MODEL,
    }


@app.get("/")
def root():
    return {
        "status": "API funcionando",
        "model": LOCAL_MODEL,
        "documents_loaded": len(documents),
        "cache_dir": str(CACHE_DIR.resolve()),
    }
