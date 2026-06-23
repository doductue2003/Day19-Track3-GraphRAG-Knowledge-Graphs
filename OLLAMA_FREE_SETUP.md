# Free Ollama Setup for the GraphRAG Lab

This project now supports a free local LLM path:

- Ollama LLM for triple extraction and final answers
- Ollama embeddings for Flat RAG vector retrieval
- NetworkX for graph construction
- Matplotlib for graph visualization

## 1. Install Ollama

Download and install Ollama from:

```text
https://ollama.com/download
```

After installation, open a new terminal and verify:

```powershell
ollama list
```

## 2. Pull Free Models

Recommended quality:

```powershell
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

If the machine is weak, use a smaller LLM:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Then run with:

```powershell
$env:OLLAMA_LLM_MODEL="qwen2.5:3b"
python graph_rag_lab.py
```

## 3. Run the Strong Free Version

```powershell
python graph_rag_lab.py
```

The script will automatically use Ollama when both models are available.

For faster testing:

```powershell
python graph_rag_lab.py --skip-embeddings --llm-extract-chunks 10
```

For a stronger submission:

```powershell
$env:OLLAMA_EXTRACT_CHUNKS="80"
python graph_rag_lab.py
```

## 4. Outputs

The deliverables are regenerated in:

```text
outputs/report.md
outputs/knowledge_graph.png
outputs/triples.csv
outputs/graph_edges.csv
outputs/benchmark_comparison.csv
```

Ollama mode is still free: it uses local CPU/GPU resources and no paid API.
