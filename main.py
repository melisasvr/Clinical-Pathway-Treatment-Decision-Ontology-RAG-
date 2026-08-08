"""
Clinical Pathway & Treatment Decision Ontology RAG (Lightweight MVP)
======================================================================
Usage:
    python main.py                              # interactive mode
    python main.py "your question here"         # single-shot mode
    python main.py --mode llm "your question"   # use Anthropic API (needs ANTHROPIC_API_KEY)
    python main.py --mode groq "your question"  # use Groq API (needs GROQ_API_KEY, free tier)
    python main.py --show-prompt "your question" # also print the raw prompt sent to the LLM

This tool is an educational demo. It is NOT a certified clinical decision
support system and must not be used for real patient care decisions.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from rag import ClinicalRAG  # noqa: E402


DISCLAIMER = (
    "=" * 70 + "\n"
    "Clinical Pathway RAG (Lightweight MVP) — EDUCATIONAL DEMO ONLY\n"
    "Not a substitute for professional medical judgment or official\n"
    "clinical guidelines. Covers only 3 demo conditions: T2DM, Hypertension, CAP.\n"
    "Type 'help' to see what you can ask.\n"
    + "=" * 70
)

EXAMPLE_QUESTIONS = [
    "What is the first-line treatment for Type 2 Diabetes?",
    "What are the symptoms of community-acquired pneumonia?",
    "Is metformin safe for a patient with renal impairment?",
    "What guideline recommends ACE inhibitors for hypertension?",
    "What treatments are contraindicated for patients with kidney disease?",
    "What conditions present with polyuria and polydipsia?",
    "What's the difference between first-line and second-line treatment for hypertension?",
    "Which treatments for Type 2 Diabetes come from the ADA 2024 guideline?",
]


def print_help(rag: ClinicalRAG):
    print("\nThis system only knows what's in data/ontology.csv and data/chunks/.")
    print("It can answer questions about conditions, symptoms, treatments,")
    print("contraindications, and which guideline a recommendation comes from.\n")

    groups = rag.list_entities()
    order = ["Condition", "Symptom", "Treatment", "PatientFactor", "Guideline"]
    for node_type in order:
        labels = groups.get(node_type, [])
        if labels:
            print(f"{node_type}s known: {', '.join(labels)}")
    print("\nExample questions you can ask:")
    for q in EXAMPLE_QUESTIONS:
        print(f"  - {q}")
    print()


def run_single(rag: ClinicalRAG, question: str, mode: str, show_prompt: bool):
    answer, prompt = rag.answer(question, mode=mode)
    if show_prompt:
        print("\n--- PROMPT SENT TO LLM / TEMPLATE ---")
        print(prompt)
        print("--- END PROMPT ---\n")
    print(f"\nQ: {question}\n")
    print(answer)
    print()


def run_interactive(rag: ClinicalRAG, mode: str, show_prompt: bool):
    print(DISCLAIMER)
    print(f"\nMode: {mode}. Type a question, or 'quit' to exit.\n")
    while True:
        try:
            question = input("Ask> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break
        if question.lower() in ("help", "?", "what can i ask", "what can i ask?"):
            print_help(rag)
            continue
        run_single(rag, question, mode, show_prompt)


def main():
    args = sys.argv[1:]
    mode = "template"
    show_prompt = False
    question = None

    i = 0
    while i < len(args):
        if args[i] == "--mode" and i + 1 < len(args):
            mode = args[i + 1]
            i += 2
        elif args[i] == "--show-prompt":
            show_prompt = True
            i += 1
        else:
            question = args[i]
            i += 1

    rag = ClinicalRAG()

    if question:
        print(DISCLAIMER)
        run_single(rag, question, mode, show_prompt)
    else:
        run_interactive(rag, mode, show_prompt)


if __name__ == "__main__":
    main()