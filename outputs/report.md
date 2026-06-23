# GraphRAG Lab Report

## Dataset
- Documents: 70
- Chunks: 4531
- Dataset source: dataset/*.txt

## Graph Construction
- Extracted triples: 43143
- LLM-extracted triples added: 0
- Graph nodes: 10152
- Graph edges: 43143
- Backend: NetworkX
- Extraction: deterministic offline rule-based triples plus co-mentioned entities

## Evaluation Summary
- Benchmark questions: 20
- Cases where GraphRAG used more connected evidence: 20
- Flat RAG retrieval: lexical cosine fallback
- Answer generator: offline extractive fallback
- GraphRAG links entities, traverses a 2-hop neighborhood, and answers from graph facts.

## Cost Analysis
- Estimated input tokens processed: 313647
- LLM token usage: 0 (offline deterministic run)
- Processing time: 47.74 seconds
- Monetary cost: 0 for this local run
- Graph build cost: one pass over chunks plus NetworkX edge insertion
- Vector index cost: not used in fallback run

## Deliverables
- Source code: graph_rag_lab.py
- Graph image: outputs/knowledge_graph.png
- Triples: outputs/triples.csv
- Benchmark table: outputs/benchmark_comparison.csv

## Research Answers
1. Entity extraction separates nodes from attributes by schema: named organizations, people, products, sectors, locations, and technologies become nodes; dates, metrics, and descriptions become properties or evidence.
2. Deduplication is important because duplicate names fragment the graph and make traversal miss facts that belong to the same real-world entity.
3. BFS graph traversal follows explicit relationships across hops, while vector search ranks text chunks by semantic or lexical similarity and may miss facts split across documents.