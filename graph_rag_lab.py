from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".matplotlib"))
OUTPUT_DIR.mkdir(exist_ok=True)

import matplotlib.pyplot as plt
import networkx as nx
import requests


CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
MAX_GRAPH_NODES_IN_IMAGE = 35
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "qwen2.5:7b")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_EXTRACT_CHUNKS = int(os.environ.get("OLLAMA_EXTRACT_CHUNKS", "30"))
EMBEDDING_CACHE_PATH = OUTPUT_DIR / "ollama_embeddings.jsonl"


FALLBACK_CORPUS = {
    "ev_market.txt": """
Tesla produces electric vehicles and invests in charging infrastructure.
Tesla competes with BYD in the electric vehicle sector.
BYD produces electric vehicles and batteries.
Government incentives support electric vehicle adoption in the United States and Europe.
Charging infrastructure accelerates electric vehicle adoption.
Battery costs influence electric vehicle market growth.
""",
    "ai_cloud.txt": """
Microsoft invests in OpenAI and offers Azure cloud infrastructure.
OpenAI develops ChatGPT and large language models.
Nvidia produces GPUs that power artificial intelligence workloads.
Microsoft Azure uses Nvidia GPUs for AI services.
Google develops Gemini and operates Google Cloud.
Amazon operates AWS and competes with Microsoft Azure in cloud computing.
""",
    "renewables.txt": """
NextEra Energy invests in renewable energy and operates wind farms.
Tesla uses battery storage for renewable energy integration.
Government policy supports renewable energy investment through tax credits.
Solar energy and wind energy reduce carbon emissions.
Lithium supply affects battery production for electric vehicles and grid storage.
""",
    "semiconductors.txt": """
TSMC manufactures advanced chips for Nvidia and Apple.
Nvidia depends on TSMC for GPU manufacturing.
Apple designs custom chips for iPhone and Mac products.
Semiconductor supply constraints affect cloud computing and artificial intelligence services.
Intel competes with TSMC in chip manufacturing.
""",
    "social_media.txt": """
Meta operates Facebook, Instagram, and WhatsApp.
Meta invests in artificial intelligence for advertising and recommendation systems.
TikTok competes with Instagram in short video social media.
Advertising revenue supports Meta and Google.
Privacy regulation affects social media platforms and digital advertising.
""",
}


QUESTIONS = [
    "How does Tesla connect to government incentives through electric vehicle adoption?",
    "Which companies connect artificial intelligence workloads to cloud infrastructure?",
    "How is Nvidia connected to Microsoft Azure?",
    "How does TSMC connect to Nvidia and Apple?",
    "What connects renewable energy investment to government policy?",
    "How do charging infrastructure and battery costs affect the electric vehicle sector?",
    "Which companies compete in cloud computing?",
    "How is OpenAI connected to Microsoft?",
    "How does lithium supply connect to electric vehicles and grid storage?",
    "Which companies are tied to digital advertising revenue?",
    "How does privacy regulation affect social media platforms?",
    "How is Google connected to AI and cloud services?",
    "Which companies produce electric vehicles?",
    "What links semiconductor supply constraints to AI services?",
    "How does Meta use artificial intelligence?",
    "How does renewable energy relate to carbon emissions?",
    "What connects TikTok and Instagram?",
    "How does Apple connect to chip manufacturing?",
    "Which facts connect batteries, renewable energy, and Tesla?",
    "Where does GraphRAG provide more connected evidence than Flat RAG?",
]


RELATION_PATTERNS = [
    (r"(.+?)\s+was founded by\s+(.+?)(?:\.|$)", "founded_by"),
    (r"(.+?)\s+founded\s+(.+?)(?:\.|$)", "founded"),
    (r"(.+?)\s+invests in\s+(.+?)(?:\.|$)", "invests_in"),
    (r"(.+?)\s+produces\s+(.+?)(?:\.|$)", "produces"),
    (r"(.+?)\s+develops\s+(.+?)(?:\.|$)", "develops"),
    (r"(.+?)\s+offers\s+(.+?)(?:\.|$)", "offers"),
    (r"(.+?)\s+operates\s+(.+?)(?:\.|$)", "operates"),
    (r"(.+?)\s+competes with\s+(.+?)\s+in\s+(.+?)(?:\.|$)", "competes_with_in"),
    (r"(.+?)\s+competes with\s+(.+?)(?:\.|$)", "competes_with"),
    (r"(.+?)\s+supports\s+(.+?)(?:\.|$)", "supports"),
    (r"(.+?)\s+accelerates\s+(.+?)(?:\.|$)", "accelerates"),
    (r"(.+?)\s+influence[s]?\s+(.+?)(?:\.|$)", "influences"),
    (r"(.+?)\s+affect[s]?\s+(.+?)(?:\.|$)", "affects"),
    (r"(.+?)\s+manufactures\s+(.+?)\s+for\s+(.+?)(?:\.|$)", "manufactures_for"),
    (r"(.+?)\s+depends on\s+(.+?)\s+for\s+(.+?)(?:\.|$)", "depends_on_for"),
    (r"(.+?)\s+uses\s+(.+?)\s+for\s+(.+?)(?:\.|$)", "uses_for"),
    (r"(.+?)\s+reduce[s]?\s+(.+?)(?:\.|$)", "reduces"),
    (r"(.+?)\s+power[s]?\s+(.+?)(?:\.|$)", "powers"),
]

RELATION_VERBS = [
    "was founded by",
    "founded",
    "invests in",
    "produces",
    "develops",
    "offers",
    "operates",
    "competes with",
    "supports",
    "accelerates",
    "influences",
    "influence",
    "affects",
    "affect",
    "manufactures",
    "depends on",
    "uses",
    "reduces",
    "reduce",
    "powers",
    "power",
]


STOPWORDS = {
    "and",
    "or",
    "the",
    "a",
    "an",
    "in",
    "on",
    "for",
    "to",
    "of",
    "with",
    "through",
    "by",
    "from",
    "how",
    "what",
    "which",
    "where",
    "does",
    "do",
    "is",
    "are",
    "than",
}

ENTITY_BLOCKLIST = {
    "A",
    "About",
    "All",
    "An",
    "And",
    "April",
    "Article",
    "At",
    "August",
    "Battery",
    "By",
    "Charging",
    "Companies",
    "Connect",
    "Connecting",
    "Contact Us",
    "Content",
    "Cookie",
    "Cookies",
    "Day",
    "Developing",
    "Download",
    "Electric",
    "Energy",
    "Evaluating",
    "Filter",
    "FlateDecode",
    "For",
    "From",
    "Full Content",
    "Global",
    "Here",
    "Home",
    "How",
    "In",
    "Is",
    "It",
    "Join",
    "June",
    "Latest",
    "Learn",
    "Link",
    "Market",
    "More",
    "News",
    "Of",
    "On",
    "Or",
    "Our",
    "Privacy",
    "Policy",
    "Query",
    "Read",
    "Revenue",
    "Related",
    "Report",
    "Research",
    "Sales",
    "See",
    "Sep",
    "Snippet",
    "Source",
    "States",
    "The",
    "This",
    "Title",
    "To",
    "Use",
    "We",
    "What",
    "When",
    "Where",
    "Which",
    "With",
    "costs",
}

PROTECTED_ENTITIES = {
    "United States",
    "New York",
    "San Francisco",
    "Los Angeles",
    "European Union",
    "Renewable Energy",
}

METADATA_PREFIXES = ("Query:", "Title:", "Link:", "Snippet:")
NOISY_LINE_PATTERNS = [
    r"^Download$",
    r"^Contact Us$",
    r"^Join our mailing list",
    r"cookies?",
    r"privacy policy",
    r"website uses",
    r"enable some basic functionality",
]


@dataclass
class Document:
    doc_id: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


class OllamaClient:
    def __init__(self, host: str = OLLAMA_HOST, llm_model: str = OLLAMA_LLM_MODEL, embed_model: str = OLLAMA_EMBED_MODEL):
        self.host = host.rstrip("/")
        self.llm_model = llm_model
        self.embed_model = embed_model

    def available(self) -> bool:
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.RequestException:
            return False
        models = {item.get("name", "") for item in response.json().get("models", [])}
        has_llm = any(name.startswith(self.llm_model) for name in models)
        has_embed = any(name.startswith(self.embed_model) for name in models)
        return has_llm and has_embed

    def missing_models(self) -> list[str]:
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.RequestException:
            return [self.llm_model, self.embed_model]
        models = {item.get("name", "") for item in response.json().get("models", [])}
        missing = []
        if not any(name.startswith(self.llm_model) for name in models):
            missing.append(self.llm_model)
        if not any(name.startswith(self.embed_model) for name in models):
            missing.append(self.embed_model)
        return missing

    def complete(self, prompt: str, temperature: float = 0.0, max_tokens: int = 700) -> str:
        payload = {
            "model": self.llm_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        response = requests.post(f"{self.host}/api/generate", json=payload, timeout=180)
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def embed(self, text: str) -> list[float]:
        payload = {"model": self.embed_model, "prompt": text}
        response = requests.post(f"{self.host}/api/embeddings", json=payload, timeout=120)
        response.raise_for_status()
        return [float(x) for x in response.json()["embedding"]]


class VectorIndex:
    def __init__(self, chunks: list[Chunk], ollama: OllamaClient):
        self.chunks = chunks
        self.ollama = ollama
        self.vectors: dict[str, list[float]] = {}

    def build(self) -> bool:
        cache = self._load_cache()
        changed = False
        for idx, chunk in enumerate(self.chunks, start=1):
            key = self._cache_key(chunk)
            if key in cache:
                self.vectors[chunk.chunk_id] = cache[key]
                continue
            vector = self.ollama.embed(chunk.text[:2000])
            self.vectors[chunk.chunk_id] = vector
            cache[key] = vector
            changed = True
            if idx % 100 == 0:
                print(f"Embedded {idx}/{len(self.chunks)} chunks")
        if changed:
            self._write_cache(cache)
        return bool(self.vectors)

    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        q_vec = self.ollama.embed(query)
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        ranked = []
        for chunk_id, vector in self.vectors.items():
            ranked.append((cosine(q_vec, vector), by_id[chunk_id]))
        return sorted(ranked, reverse=True, key=lambda item: item[0])[:k]

    def _cache_key(self, chunk: Chunk) -> str:
        digest = hashlib.sha1(chunk.text.encode("utf-8", errors="ignore")).hexdigest()
        return f"{self.ollama.embed_model}|{chunk.chunk_id}|{digest}"

    def _load_cache(self) -> dict[str, list[float]]:
        if not EMBEDDING_CACHE_PATH.exists():
            return {}
        cache = {}
        with EMBEDDING_CACHE_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    cache[item["key"]] = item["vector"]
                except (json.JSONDecodeError, KeyError):
                    continue
        return cache

    def _write_cache(self, cache: dict[str, list[float]]) -> None:
        with EMBEDDING_CACHE_PATH.open("w", encoding="utf-8") as f:
            for key, vector in cache.items():
                f.write(json.dumps({"key": key, "vector": vector}) + "\n")


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    a_norm = math.sqrt(sum(x * x for x in a))
    b_norm = math.sqrt(sum(y * y for y in b))
    return dot / (a_norm * b_norm + 1e-12)


def normalize_entity(value: str) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    value = value.strip(" .,:;\"'")
    if value not in PROTECTED_ENTITIES:
        parts = value.split()
        while len(parts) > 1 and parts[-1] in ENTITY_BLOCKLIST:
            parts.pop()
        while len(parts) > 1 and parts[0] in ENTITY_BLOCKLIST:
            parts.pop(0)
        value = " ".join(parts)
    fixes = {
        "Ai": "AI",
        "Aws": "AWS",
        "Gpus": "GPUs",
        "Gpu": "GPU",
        "Tsmc": "TSMC",
        "Byd": "BYD",
    }
    words = []
    for word in value.split():
        words.append(fixes.get(word, word))
    return " ".join(words)


def is_good_entity(value: str) -> bool:
    value = normalize_entity(value)
    if not value or value in ENTITY_BLOCKLIST:
        return False
    if len(value) <= 2 and value not in {"AI", "EV", "US", "EU"}:
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?%?", value):
        return False
    tokens = tokenize(value)
    return bool(tokens) or value in {"AI", "AWS", "BYD", "TSMC", "US", "EU"}


def clean_document_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "Full Content:":
            continue
        if any(line.startswith(prefix) for prefix in METADATA_PREFIXES):
            continue
        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in NOISY_LINE_PATTERNS):
            continue
        line = (
            line.replace("Â ", " ")
            .replace("â€™", "'")
            .replace("â€œ", '"')
            .replace("â€", '"')
            .replace("â€“", "-")
        )
        lines.append(line)
    return "\n".join(lines)


def load_documents() -> tuple[list[Document], bool]:
    paths = sorted(DATASET_DIR.glob("*.txt"))
    if paths:
        docs = []
        for path in paths:
            text = clean_document_text(path.read_text(encoding="utf-8", errors="ignore"))
            docs.append(Document(path.name, text))
        return docs, False

    return [Document(name, text.strip()) for name, text in FALLBACK_CORPUS.items()], True


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def make_chunks(docs: list[Document]) -> list[Chunk]:
    chunks = []
    for doc in docs:
        for idx, text in enumerate(chunk_text(doc.text)):
            chunks.append(Chunk(f"{doc.doc_id}::ch{idx}", doc.doc_id, text))
    return chunks


def split_objects(value: str) -> list[str]:
    pieces = re.split(r"\s*,\s*|\s+and\s+", value)
    return [normalize_entity(piece) for piece in pieces if normalize_entity(piece)]


def entity_candidates(text: str) -> list[str]:
    known_phrases = [
        "artificial intelligence",
        "cloud computing",
        "electric vehicle adoption",
        "electric vehicles",
        "electric vehicle sector",
        "charging infrastructure",
        "government incentives",
        "government policy",
        "renewable energy",
        "battery storage",
        "battery production",
        "digital advertising",
        "privacy regulation",
        "semiconductor supply constraints",
        "large language models",
        "social media",
        "grid storage",
    ]
    found = []
    lower = text.lower()
    for phrase in known_phrases:
        if phrase in lower:
            found.append(normalize_entity(phrase))

    cap_matches = re.findall(r"\b(?:[A-Z][A-Za-z0-9&.-]*|AWS|AI|GPU|GPUs|TSMC|BYD)(?:\s+(?:[A-Z][A-Za-z0-9&.-]*|AWS|AI|GPU|GPUs|TSMC|BYD))*", text)
    found.extend(normalize_entity(match) for match in cap_matches)
    return sorted(set(x for x in found if is_good_entity(x)), key=str.lower)


def expand_clauses(sentence: str) -> list[str]:
    sentence = sentence.strip()
    first_relation = re.search("|".join(re.escape(v) for v in RELATION_VERBS), sentence, flags=re.IGNORECASE)
    if not first_relation:
        return [sentence]

    subject = sentence[: first_relation.start()].strip()
    parts = re.split(
        r"\s+and\s+(?=(?:was founded by|founded|invests in|produces|develops|offers|operates|competes with|supports|accelerates|influences|influence|affects|affect|manufactures|depends on|uses|reduces|reduce|powers|power)\b)",
        sentence,
        flags=re.IGNORECASE,
    )
    if len(parts) == 1:
        return [sentence]

    clauses = [parts[0].strip()]
    for part in parts[1:]:
        clauses.append(f"{subject} {part.strip()}")
    return clauses


def has_relation_verb(text: str) -> bool:
    lower = text.lower()
    return any(verb in lower for verb in RELATION_VERBS)


def extract_triples(chunks: list[Chunk]) -> list[dict[str, str]]:
    triples = []
    for chunk in chunks:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if s.strip()]
        for sentence in sentences:
            matched = False
            for clause in expand_clauses(sentence):
                for pattern, relation in RELATION_PATTERNS:
                    match = re.match(pattern, clause, flags=re.IGNORECASE)
                    if not match:
                        continue
                    groups = [normalize_entity(g) for g in match.groups()]
                    if has_relation_verb(groups[0]):
                        continue
                    if relation == "competes_with_in" and len(groups) == 3:
                        subj, obj, sector = groups
                        if is_good_entity(subj) and is_good_entity(obj):
                            triples.append(row(chunk, subj, "competes_with", obj, sentence))
                        if is_good_entity(subj) and is_good_entity(sector):
                            triples.append(row(chunk, subj, "operates_in", sector, sentence))
                        if is_good_entity(obj) and is_good_entity(sector):
                            triples.append(row(chunk, obj, "operates_in", sector, sentence))
                    elif relation == "manufactures_for" and len(groups) == 3:
                        subj, thing, customer = groups
                        if is_good_entity(subj) and is_good_entity(thing):
                            triples.append(row(chunk, subj, "manufactures", thing, sentence))
                        if is_good_entity(subj) and is_good_entity(customer):
                            triples.append(row(chunk, subj, "supplier_for", customer, sentence))
                    elif relation in {"depends_on_for", "uses_for"} and len(groups) == 3:
                        subj, obj, purpose = groups
                        if is_good_entity(subj) and is_good_entity(obj):
                            triples.append(row(chunk, subj, relation, obj, sentence))
                        if is_good_entity(obj) and is_good_entity(purpose):
                            triples.append(row(chunk, obj, "supports", purpose, sentence))
                    else:
                        subj, obj = groups[0], groups[1]
                        for item in split_objects(obj):
                            if is_good_entity(subj) and is_good_entity(item) and not has_relation_verb(item):
                                triples.append(row(chunk, subj, relation, item, sentence))
                    matched = True
                    break
            if not matched:
                ents = entity_candidates(sentence)
                for a, b in combinations(ents[:5], 2):
                    triples.append(row(chunk, a, "mentioned_with", b, sentence))

    seen = set()
    unique = []
    for triple in triples:
        key = (triple["subject"].lower(), triple["relation"], triple["object"].lower(), triple["chunk_id"])
        if key not in seen and triple["subject"].lower() != triple["object"].lower():
            unique.append(triple)
            seen.add(key)
    return unique


def extract_triples_with_ollama(chunks: list[Chunk], ollama: OllamaClient, limit: int = OLLAMA_EXTRACT_CHUNKS) -> list[dict[str, str]]:
    selected = pick_representative_chunks(chunks, limit)
    triples = []
    for idx, chunk in enumerate(selected, start=1):
        prompt = (
            "Extract a knowledge graph from the text. Return ONLY valid JSON with this exact shape:\n"
            '{"triples":[{"subject":"","subject_type":"","relation":"","object":"","object_type":"","confidence":0.0,"evidence":""}]}\n'
            "Rules:\n"
            "- Use concise named entities, products, sectors, technologies, policies, places, or organizations.\n"
            "- relation must be snake_case, e.g. supports, competes_with, invests_in, affects, located_in.\n"
            "- Keep evidence as a short quote or sentence from the text.\n"
            "- Return at most 12 high-value triples.\n\n"
            f"TEXT:\n{chunk.text[:2800]}"
        )
        try:
            raw = ollama.complete(prompt, max_tokens=1000)
            data = parse_json_object(raw)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            continue
        for item in data.get("triples", []):
            subject = normalize_entity(str(item.get("subject", "")))
            relation = re.sub(r"[^a-z0-9_]+", "_", str(item.get("relation", "")).lower()).strip("_")
            obj = normalize_entity(str(item.get("object", "")))
            evidence = str(item.get("evidence", "")).strip() or chunk.text[:220]
            if is_good_entity(subject) and relation and is_good_entity(obj):
                triples.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "subject": subject,
                        "relation": relation,
                        "object": obj,
                        "evidence": evidence,
                    }
                )
        if idx % 10 == 0:
            print(f"LLM extraction {idx}/{len(selected)} chunks")
    return triples


def pick_representative_chunks(chunks: list[Chunk], limit: int) -> list[Chunk]:
    if limit <= 0:
        return []
    scored = []
    keywords = {
        "electric",
        "vehicle",
        "charging",
        "policy",
        "incentive",
        "government",
        "renewable",
        "energy",
        "battery",
        "artificial",
        "intelligence",
        "cloud",
        "semiconductor",
        "nvidia",
        "tesla",
        "microsoft",
        "openai",
        "google",
        "byd",
        "tsmc",
    }
    for chunk in chunks:
        tokens = set(tokenize(chunk.text))
        score = len(tokens & keywords)
        scored.append((score, -len(chunk.text), chunk))
    selected = [chunk for _, _, chunk in sorted(scored, reverse=True)[:limit]]
    return selected


def parse_json_object(raw: str) -> dict:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object found")
        return json.loads(match.group(0))


def row(chunk: Chunk, subject: str, relation: str, obj: str, sentence: str) -> dict[str, str]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "subject": normalize_entity(subject),
        "relation": relation,
        "object": normalize_entity(obj),
        "evidence": sentence.strip(),
    }


def build_graph(triples: list[dict[str, str]]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for triple in triples:
        graph.add_node(triple["subject"])
        graph.add_node(triple["object"])
        graph.add_edge(
            triple["subject"],
            triple["object"],
            relation=triple["relation"],
            chunk_id=triple["chunk_id"],
            doc_id=triple["doc_id"],
            evidence=triple["evidence"],
        )
    return graph


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def score_text(query: str, text: str) -> float:
    q = Counter(tokenize(query))
    d = Counter(tokenize(text))
    if not q or not d:
        return 0.0
    dot = sum(q[t] * d[t] for t in q)
    q_norm = math.sqrt(sum(v * v for v in q.values()))
    d_norm = math.sqrt(sum(v * v for v in d.values()))
    return dot / (q_norm * d_norm)


def flat_rag(query: str, chunks: list[Chunk], k: int = 4, vector_index: VectorIndex | None = None, ollama: OllamaClient | None = None) -> dict[str, str]:
    retrieval_mode = "lexical"
    if vector_index is not None and vector_index.vectors:
        hits = [chunk for _, chunk in vector_index.search(query, k=k)]
        retrieval_mode = "ollama_vector"
    else:
        ranked = sorted(((score_text(query, chunk.text), chunk) for chunk in chunks), reverse=True, key=lambda x: x[0])
        hits = [chunk for score, chunk in ranked[:k] if score > 0]
    context = " ".join(hit.text for hit in hits)
    answer = answer_with_ollama(query, context, ollama, mode="flat_rag") if ollama else extractive_answer(query, context)
    return {
        "answer": answer,
        "sources": "; ".join(hit.chunk_id for hit in hits) or "(none)",
        "retrieval_mode": retrieval_mode,
    }


def link_entities(query: str, graph: nx.MultiDiGraph) -> list[str]:
    lower = query.lower()
    direct = [
        node
        for node in graph.nodes
        if re.search(r"(?<![a-z0-9])" + re.escape(node.lower()) + r"(?![a-z0-9])", lower)
    ]
    if direct:
        return sorted(set(direct), key=lambda n: graph.degree(n), reverse=True)[:5]

    scored = []
    q_tokens = set(tokenize(query))
    for node in graph.nodes:
        overlap = len(q_tokens & set(tokenize(node)))
        if overlap:
            scored.append((overlap, graph.degree(node), node))
    return [node for _, _, node in sorted(scored, reverse=True)[:5]]


def graph_context(query: str, graph: nx.MultiDiGraph, hops: int = 2) -> tuple[list[str], list[str]]:
    seeds = link_entities(query, graph)
    nodes = set(seeds)
    frontier = set(seeds)
    for _ in range(hops):
        next_frontier = set()
        for node in frontier:
            next_frontier.update(graph.successors(node))
            next_frontier.update(graph.predecessors(node))
        nodes.update(next_frontier)
        frontier = next_frontier

    facts = []
    for u, v, data in graph.subgraph(nodes).edges(data=True):
        fact = f"{u} --{data['relation']}--> {v}. Evidence: {data['evidence']}"
        facts.append(fact)
    facts = sorted(set(facts), key=lambda f: (-score_text(query, f), f))
    return seeds, facts[:12]


def graphrag(query: str, graph: nx.MultiDiGraph, ollama: OllamaClient | None = None) -> dict[str, str]:
    seeds, facts = graph_context(query, graph)
    context = "\n".join(facts)
    answer = answer_with_ollama(query, context, ollama, mode="graphrag") if ollama else extractive_answer(query, " ".join(facts), facts=facts)
    return {
        "answer": answer,
        "seeds": "; ".join(seeds) or "(none)",
        "facts_used": "\n".join(facts[:6]) or "(none)",
    }


def answer_with_ollama(query: str, context: str, ollama: OllamaClient | None, mode: str) -> str:
    if not ollama or not context.strip():
        return "Not enough evidence found in the available corpus."
    label = "KNOWLEDGE GRAPH FACTS" if mode == "graphrag" else "RETRIEVED PASSAGES"
    prompt = (
        "Answer the question using only the provided context. "
        "Be concise, cite the key entities, and say when evidence is insufficient.\n\n"
        f"QUESTION:\n{query}\n\n"
        f"{label}:\n{context[:5500]}\n\n"
        "ANSWER:"
    )
    try:
        return ollama.complete(prompt, max_tokens=550)
    except requests.RequestException:
        return extractive_answer(query, context)


def extractive_answer(query: str, context: str, facts: list[str] | None = None) -> str:
    if not context.strip():
        return "Not enough evidence found in the available corpus."
    sentences = re.split(r"(?<=[.!?])\s+", context)
    ranked = sorted(((score_text(query, sentence), sentence.strip()) for sentence in sentences if sentence.strip()), reverse=True)
    selected = [sentence for score, sentence in ranked[:4] if score > 0]
    if not selected and facts:
        selected = facts[:3]
    if not selected:
        selected = sentences[:2]
    return " ".join(dict.fromkeys(selected))


def draw_graph(graph: nx.MultiDiGraph, output_path: Path) -> None:
    top_nodes = [node for node, _ in sorted(graph.degree, key=lambda item: item[1], reverse=True)[:MAX_GRAPH_NODES_IN_IMAGE]]
    subgraph = graph.subgraph(top_nodes)
    plt.figure(figsize=(16, 10))
    pos = nx.spring_layout(subgraph, seed=42, k=0.85)
    degrees = dict(subgraph.degree())
    sizes = [450 + degrees[node] * 90 for node in subgraph.nodes]
    nx.draw_networkx_nodes(subgraph, pos, node_size=sizes, node_color="#90caf9", edgecolors="#1f2937", linewidths=0.8)
    nx.draw_networkx_edges(subgraph, pos, arrows=True, alpha=0.28, edge_color="#455a64", arrowsize=12)
    nx.draw_networkx_labels(subgraph, pos, font_size=8)
    edge_labels = {}
    for u, v, data in subgraph.edges(data=True):
        edge_labels[(u, v)] = data.get("relation", "related_to")
    nx.draw_networkx_edge_labels(subgraph, pos, edge_labels=edge_labels, font_size=6, label_pos=0.55)
    plt.title("Knowledge Graph - top connected entities")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    docs: list[Document],
    chunks: list[Chunk],
    triples: list[dict[str, str]],
    graph: nx.MultiDiGraph,
    benchmark: list[dict[str, str]],
    elapsed: float,
    fallback_used: bool,
    ollama_enabled: bool,
    vector_enabled: bool,
    llm_triples: int,
) -> None:
    better_cases = [row for row in benchmark if row["graph_advantage"] == "yes"]
    token_estimate = sum(len(tokenize(chunk.text)) for chunk in chunks)
    lines = [
        "# GraphRAG Lab Report",
        "",
        "## Dataset",
        f"- Documents: {len(docs)}",
        f"- Chunks: {len(chunks)}",
        f"- Dataset source: {'fallback sample corpus because dataset/*.txt is empty' if fallback_used else 'dataset/*.txt'}",
        "",
        "## Graph Construction",
        f"- Extracted triples: {len(triples)}",
        f"- LLM-extracted triples added: {llm_triples}",
        f"- Graph nodes: {graph.number_of_nodes()}",
        f"- Graph edges: {graph.number_of_edges()}",
        "- Backend: NetworkX",
        f"- Extraction: {'Ollama-assisted extraction plus rule-based triples' if ollama_enabled and llm_triples else 'deterministic offline rule-based triples plus co-mentioned entities'}",
        "",
        "## Evaluation Summary",
        f"- Benchmark questions: {len(benchmark)}",
        f"- Cases where GraphRAG used more connected evidence: {len(better_cases)}",
        f"- Flat RAG retrieval: {'Ollama embeddings + cosine vector search' if vector_enabled else 'lexical cosine fallback'}",
        f"- Answer generator: {'Ollama local LLM' if ollama_enabled else 'offline extractive fallback'}",
        "- GraphRAG links entities, traverses a 2-hop neighborhood, and answers from graph facts.",
        "",
        "## Cost Analysis",
        f"- Estimated input tokens processed: {token_estimate}",
        f"- LLM token usage: {'local Ollama only; no paid API usage' if ollama_enabled else '0 (offline deterministic run)'}",
        f"- Processing time: {elapsed:.2f} seconds",
        "- Monetary cost: 0 for this local run",
        "- Graph build cost: one pass over chunks plus NetworkX edge insertion",
        "- Vector index cost: local embedding calls only" if vector_enabled else "- Vector index cost: not used in fallback run",
        "",
        "## Deliverables",
        "- Source code: graph_rag_lab.py",
        "- Graph image: outputs/knowledge_graph.png",
        "- Triples: outputs/triples.csv",
        "- Benchmark table: outputs/benchmark_comparison.csv",
        "",
        "## Research Answers",
        "1. Entity extraction separates nodes from attributes by schema: named organizations, people, products, sectors, locations, and technologies become nodes; dates, metrics, and descriptions become properties or evidence.",
        "2. Deduplication is important because duplicate names fragment the graph and make traversal miss facts that belong to the same real-world entity.",
        "3. BFS graph traversal follows explicit relationships across hops, while vector search ranks text chunks by semantic or lexical similarity and may miss facts split across documents.",
    ]
    (OUTPUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def dedupe_triples(triples: list[dict[str, str]]) -> list[dict[str, str]]:
    seen = set()
    unique = []
    for triple in triples:
        key = (triple["subject"].lower(), triple["relation"], triple["object"].lower(), triple["chunk_id"])
        if key in seen or triple["subject"].lower() == triple["object"].lower():
            continue
        seen.add(key)
        unique.append(triple)
    return unique


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a free local GraphRAG lab pipeline.")
    parser.add_argument("--no-ollama", action="store_true", help="Disable Ollama even when it is available.")
    parser.add_argument("--skip-embeddings", action="store_true", help="Skip Ollama vector index and use lexical Flat RAG.")
    parser.add_argument(
        "--llm-extract-chunks",
        type=int,
        default=OLLAMA_EXTRACT_CHUNKS,
        help="Number of representative chunks to enhance with Ollama triple extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    OUTPUT_DIR.mkdir(exist_ok=True)

    docs, fallback_used = load_documents()
    chunks = make_chunks(docs)

    ollama = None
    if not args.no_ollama:
        candidate = OllamaClient()
        if candidate.available():
            ollama = candidate
            print(f"Ollama enabled: LLM={candidate.llm_model}, embeddings={candidate.embed_model}")
        else:
            missing = candidate.missing_models()
            print("Ollama is not ready; falling back to offline mode.")
            print("To enable the free LLM/vector path, install Ollama and run:")
            for model in missing:
                print(f"  ollama pull {model}")

    triples = extract_triples(chunks)
    llm_triples = []
    if ollama and args.llm_extract_chunks > 0:
        llm_triples = extract_triples_with_ollama(chunks, ollama, limit=args.llm_extract_chunks)
        triples = dedupe_triples(triples + llm_triples)

    graph = build_graph(triples)

    vector_index = None
    if ollama and not args.skip_embeddings:
        vector_index = VectorIndex(chunks, ollama)
        try:
            vector_index.build()
        except requests.RequestException as exc:
            print(f"Vector index failed, using lexical fallback: {exc}")
            vector_index = None

    write_csv(
        OUTPUT_DIR / "triples.csv",
        triples,
        ["chunk_id", "doc_id", "subject", "relation", "object", "evidence"],
    )
    edge_rows = [
        {
            "source": u,
            "relation": data["relation"],
            "target": v,
            "doc_id": data["doc_id"],
            "chunk_id": data["chunk_id"],
            "evidence": data["evidence"],
        }
        for u, v, data in graph.edges(data=True)
    ]
    write_csv(OUTPUT_DIR / "graph_edges.csv", edge_rows, ["source", "relation", "target", "doc_id", "chunk_id", "evidence"])
    draw_graph(graph, OUTPUT_DIR / "knowledge_graph.png")

    benchmark = []
    for question in QUESTIONS:
        flat = flat_rag(question, chunks, vector_index=vector_index, ollama=ollama)
        graph_answer = graphrag(question, graph, ollama=ollama)
        graph_facts = graph_answer["facts_used"].count("\n") + (0 if graph_answer["facts_used"] == "(none)" else 1)
        graph_advantage = "yes" if graph_facts >= 3 and graph_answer["seeds"] != "(none)" else "no"
        benchmark.append(
            {
                "question": question,
                "flat_rag_answer": flat["answer"],
                "flat_rag_sources": flat["sources"],
                "flat_rag_retrieval": flat["retrieval_mode"],
                "graphrag_answer": graph_answer["answer"],
                "graph_seeds": graph_answer["seeds"],
                "graph_facts_used": graph_answer["facts_used"],
                "graph_advantage": graph_advantage,
            }
        )
    write_csv(
        OUTPUT_DIR / "benchmark_comparison.csv",
        benchmark,
        [
            "question",
            "flat_rag_answer",
            "flat_rag_sources",
            "flat_rag_retrieval",
            "graphrag_answer",
            "graph_seeds",
            "graph_facts_used",
            "graph_advantage",
        ],
    )

    elapsed = time.perf_counter() - start
    write_report(
        docs,
        chunks,
        triples,
        graph,
        benchmark,
        elapsed,
        fallback_used,
        ollama_enabled=ollama is not None,
        vector_enabled=vector_index is not None,
        llm_triples=len(llm_triples),
    )

    print(f"Documents: {len(docs)} ({'fallback corpus' if fallback_used else 'dataset'})")
    print(f"Chunks: {len(chunks)}")
    print(f"Triples: {len(triples)}")
    print(f"LLM triples added: {len(llm_triples)}")
    print(f"Flat RAG: {'Ollama vector embeddings' if vector_index else 'lexical fallback'}")
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
