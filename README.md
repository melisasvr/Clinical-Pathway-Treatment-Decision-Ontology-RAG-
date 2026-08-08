# Clinical Pathway & Treatment Decision Ontology RAG (Lightweight MVP)

A small, ontology-backed retrieval-augmented generation (RAG) system for
clinical pathway and treatment questions. Runs on a normal laptop no GPU,
no database server, minimal RAM, no paid API required.

> ⚠️ **Educational demo only. Not a certified clinical decision support
> tool. Do not use for real patient care.** Covers three demo conditions
> Type 2 Diabetes, Hypertension, and Community-Acquired Pneumonia with a
> small set of hand-curated, simplified facts. See **Warnings** below.

## Project Structure

```
clinical_rag/
├── data/
│   ├── ontology.csv             # knowledge graph as flat rows (edit to add facts)
│   ├── aliases.csv              # alternate names/abbreviations for entity matching
│   ├── sources.csv              # guideline citations
│   ├── chunks/*.txt             # narrative text passages, one file per condition
│   └── graph.json               # generated — the graph, cached to disk
├── src/
│   ├── graph_builder.py         # CSV -> NetworkX graph
│   ├── graph_retriever.py       # entity matching + 1-hop fact retrieval
│   ├── text_retriever.py        # TF-IDF passage retrieval (default, no downloads)
│   ├── embedding_retriever.py   # MiniLM semantic retrieval (optional upgrade)
│   └── rag.py                   # orchestrates retrieval, prompting, and generation
├── main.py                      # CLI: interactive or single-question mode
├── streamlit_app.py             # web UI
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
python src/graph_builder.py     # builds data/graph.json from ontology.csv
```

## Usage

### Web UI

```bash
streamlit run streamlit_app.py
```
This is the primary way to use the system. The sidebar includes a
password-masked field for your Groq API key — entered keys are held only
in memory for the session and are never written to disk. Get a free key at
[console.groq.com/keys](https://console.groq.com/keys).

### CLI

**Single question (template mode — no API key needed):**
```bash
python main.py "Is metformin safe for a patient with renal impairment?"
```

**Interactive mode:**
```bash
python main.py
```
Type `help` at the prompt to see every condition, symptom, treatment, and
guideline the system currently knows, plus example questions.

**With a real LLM, via Groq's free tier:**
```bash
python main.py --mode groq "What is the first-line treatment for hypertension?"
```
Requires `GROQ_API_KEY` set as an environment variable.

**Inspect the exact prompt sent to the model:**
```bash
python main.py --show-prompt "your question"
```

## How It Works — Hybrid Retrieval

1. **Entity matching** — the question is scanned for known entity names and
   aliases (simple substring matching against `data/aliases.csv` and node
   labels; no NER model needed at this scale).
2. **Graph retrieval** — matched entities' 1-hop neighborhood is pulled
   from the NetworkX graph as structured facts: symptoms, treatments,
   contraindications, and guideline sources.
3. **Text retrieval** — the question is compared via TF-IDF cosine
   similarity against narrative text chunks, surfacing supporting context
   and nuance the graph alone doesn't capture.
4. **Merge and generate** — graph facts and text passages are combined into
   a single, clearly labeled evidence block and passed to either a
   deterministic template formatter (no LLM, zero cost) or an LLM with a
   strict "answer only from the provided evidence" system prompt.

## Adding New Data

Everything flows from `data/ontology.csv`. To add a new condition:

1. Add rows to `ontology.csv` (`condition, relation, target, target_type,
   line, source_guideline, notes`).
2. Add any alternate names to `aliases.csv` so casually phrased questions
   still match.
3. Add a short narrative `.txt` file to `data/chunks/` for text-retrieval
   context.
4. Re-run `python src/graph_builder.py` to rebuild `graph.json`.

No ingestion pipeline required — edit the CSV/text files and rebuild.

## Optional Upgrades

- **Semantic retrieval:** swap `text_retriever.TextRetriever` for
  `embedding_retriever.EmbeddingRetriever` in `rag.py` for paraphrase-
  tolerant matching. Requires `pip install sentence-transformers`
  (~80MB one-time download).
- **Larger corpora:** if your text corpus grows past a few thousand
  chunks, consider `faiss-cpu` for faster similarity search — unnecessary
  at MVP scale.

## Warnings on Medical Accuracy

- **This is a demo, not a clinical tool.** The ontology contains roughly
  30 hand-picked, simplified facts across three conditions it is not
  comprehensive and is not guaranteed to be current.
- **The LLM is instructed to answer only from retrieved evidence** and to
  state explicitly when evidence is insufficient, rather than fall back on
  its own training knowledge. This is enforced via the system prompt in
  `rag.py`, not a hard guarantee always verify important answers against
  the cited guideline directly.
- **Guidelines change over time.** Treatment recommendations (e.g.,
  diabetes first-line therapy) are periodically updated. Every fact here
  is tagged with a guideline ID and year in `sources.csv` check the
  source before relying on an answer.
- **Contraindication facts here are simplified.** Real-world
  contraindication decisions depend on severity, drug interactions, and
  individual patient context that this small graph does not model.
- **Do not deploy this for real clinical decisions** without formal
  validation, a substantially larger and clinician-reviewed knowledge
  base, and appropriate regulatory review.

## Contributing
- Contributions, suggestions, and bug reports are welcome.
- To contribute:
- Fork the repository (or, if working locally, create a new branch).
- Make your changes.