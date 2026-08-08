"""
rag.py
------
Orchestrates the full pipeline:
  1. Graph retrieval (structured facts)
  2. Text retrieval (TF-IDF passages)
  3. Merge into a single, clearly-labeled evidence block
  4. Build a grounded prompt that forbids the model from using outside knowledge
  5. Generate an answer (pluggable: template-only mode, or real LLM call)

Three generation modes are supported:
  - "template": no LLM needed at all — just formats retrieved evidence into
    a readable answer. Useful for testing retrieval quality with zero API cost.
  - "llm": sends the grounded prompt to Anthropic's API (paid).
    Requires ANTHROPIC_API_KEY (env var or passed-in api_key).
  - "groq": sends the grounded prompt to Groq's API (free tier available).
    Requires GROQ_API_KEY (env var or passed-in api_key).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from graph_builder import load_graph_json
from graph_retriever import retrieve_graph_facts, format_fact, load_aliases
from text_retriever import TextRetriever

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_PATH = os.path.join(HERE, "data", "graph.json")
CHUNKS_DIR = os.path.join(HERE, "data", "chunks")
ALIASES_PATH = os.path.join(HERE, "data", "aliases.csv")

SYSTEM_PROMPT = """You are a clinical pathway assistant. You must answer ONLY using the
EVIDENCE provided below. Do not use any outside medical knowledge, even if you
believe you know the answer.

Rules:
- If the evidence does not contain enough information to answer, say so explicitly.
  Do not guess or fill gaps with general knowledge.
- Always cite which guideline each recommendation comes from, if given.
- Be concise and clinically precise. Do not add disclaimers about being an AI unless
  directly relevant.
- This tool is for educational/demo purposes only, not real clinical decision-making.
  If the question implies an actual treatment decision, remind the user to confirm
  with a licensed clinician and current official guidelines.
"""


class ClinicalRAG:
    def __init__(self):
        self.graph = load_graph_json(GRAPH_PATH)
        self.text_retriever = TextRetriever(CHUNKS_DIR)
        self.aliases = load_aliases(ALIASES_PATH)

    def list_entities(self):
        """Return node labels grouped by type — used to build a 'what can I ask' help view."""
        groups = {}
        for node_id, attrs in self.graph.nodes(data=True):
            node_type = attrs.get("type", "Unknown")
            label = attrs.get("label", node_id)
            groups.setdefault(node_type, []).append(label)
        for v in groups.values():
            v.sort()
        return groups

    def retrieve(self, question: str, top_k_text: int = 3):
        graph_facts = retrieve_graph_facts(question, self.graph, self.aliases)
        text_results = self.text_retriever.retrieve(question, top_k=top_k_text)
        return graph_facts, text_results

    def build_prompt(self, question: str, graph_facts, text_results) -> str:
        parts = ["EVIDENCE:\n"]

        if graph_facts:
            parts.append("### Structured knowledge graph facts:")
            for fact in graph_facts:
                parts.append(format_fact(fact))
        else:
            parts.append("### Structured knowledge graph facts:\n(none matched)")

        parts.append("\n### Supporting text passages:")
        if text_results:
            for chunk, score in text_results:
                parts.append(f"[{chunk.doc_id}] {chunk.text}")
        else:
            parts.append("(none matched)")

        parts.append(f"\nQUESTION: {question}\n")
        parts.append("Answer using only the evidence above.")
        return "\n".join(parts)

    def answer(self, question: str, mode: str = "template", top_k_text: int = 3,
               api_key: str = None):
        graph_facts, text_results = self.retrieve(question, top_k_text=top_k_text)
        prompt = self.build_prompt(question, graph_facts, text_results)

        if mode == "template":
            return self._template_answer(question, graph_facts, text_results), prompt
        elif mode == "llm":
            return self._llm_answer(prompt, api_key=api_key), prompt
        elif mode == "groq":
            return self._groq_answer(prompt, api_key=api_key), prompt
        else:
            raise ValueError(f"Unknown mode: {mode}")

    # ---------- Mode 1: no-LLM template answer (good for testing retrieval) ----------
    def _template_answer(self, question, graph_facts, text_results) -> str:
        if not graph_facts and not text_results:
            return ("I don't have information relevant to this question in my "
                     "current knowledge base. This system only covers a small "
                     "set of conditions (Type 2 Diabetes, Hypertension, "
                     "Community-Acquired Pneumonia) — please consult official "
                     "clinical resources.")

        lines = []
        if graph_facts:
            lines.append("Based on the knowledge graph:")
            for fact in graph_facts:
                lines.append("  " + format_fact(fact))
        if text_results:
            lines.append("\nSupporting context:")
            for chunk, score in text_results[:2]:
                snippet = chunk.text[:280].rsplit(" ", 1)[0] + "..."
                lines.append(f"  ({chunk.doc_id}) {snippet}")
        lines.append("\n[Educational demo only — confirm with a licensed "
                      "clinician and current official guidelines before "
                      "making any treatment decision.]")
        return "\n".join(lines)

    # ---------- Mode 2: real LLM call (Anthropic API) ----------
    def _llm_answer(self, prompt: str, api_key: str = None) -> str:
        try:
            import anthropic
        except ImportError:
            return ("[LLM mode requires the 'anthropic' package: "
                    "pip install anthropic. Falling back is not automatic — "
                    "install it and set ANTHROPIC_API_KEY, or use mode='template'.]")

        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return ("[LLM mode requires ANTHROPIC_API_KEY to be set in your "
                    "environment. Use mode='template' to test without an API key.]")

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    # ---------- Mode 3: real LLM call (Groq API — free tier) ----------
    def _groq_answer(self, prompt: str, api_key: str = None) -> str:
        try:
            from groq import Groq
        except ImportError:
            return ("[Groq mode requires the 'groq' package: "
                    "pip install groq. Then provide GROQ_API_KEY, or use mode='template'.]")

        api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            return ("[Groq mode requires a GROQ_API_KEY. Get a free key at "
                    "https://console.groq.com/keys — use mode='template' to test "
                    "without one.]")

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            max_tokens=500,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content


if __name__ == "__main__":
    rag = ClinicalRAG()

    questions = [
        "What is the first-line treatment for Type 2 Diabetes?",
        "Is metformin safe for a patient with renal impairment?",
        "What are the symptoms of community-acquired pneumonia?",
    ]

    for q in questions:
        print("=" * 70)
        print(f"Q: {q}\n")
        answer, _prompt = rag.answer(q, mode="template")
        print(answer)
        print()