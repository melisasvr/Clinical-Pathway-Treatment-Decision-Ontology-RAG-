"""
graph_retriever.py
-------------------
Given a question, find matching entities in the graph (simple keyword/substring
matching no NER model needed at this scale) and pull their 1-hop neighborhood
as clean, human-readable "fact" strings.

This is the "structured evidence" half of hybrid retrieval. The other half
(unstructured text chunks) lives in text_retriever.py.
"""

import csv
import os
import re
import networkx as nx
from typing import List, Dict


def load_aliases(csv_path: str) -> Dict[str, List[str]]:
    """Load node_id -> [alias, alias, ...] from data/aliases.csv.
    Returns an empty dict (matching still works via label/id) if the file
    is missing, so this stays optional.
    """
    aliases: Dict[str, List[str]] = {}
    if not os.path.exists(csv_path):
        return aliases
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            node_id = row["node_id"].strip()
            alias = row["alias"].strip().lower()
            aliases.setdefault(node_id, []).append(alias)
    return aliases


def find_matching_nodes(question: str, graph: nx.DiGraph,
                         aliases: Dict[str, List[str]] = None) -> List[str]:
    """Simple entity matcher: checks whether each node's label, id, or any
    known alias appears as a substring of the (lowercased) question.
    Good enough at small graph scale; replace with a real NER/entity-linker
    if the graph grows past a few hundred nodes.
    """
    aliases = aliases or {}
    q = question.lower()
    matches = []
    for node_id, attrs in graph.nodes(data=True):
        label = attrs.get("label", node_id).lower()
        node_id_norm = node_id.lower().replace("_", " ")
        node_aliases = aliases.get(node_id, [])

        if label in q or node_id_norm in q or any(a in q for a in node_aliases):
            matches.append(node_id)
            continue

        # also try matching individual significant words (>=4 chars)
        # to catch partial mentions like "metformin" inside "is metformin safe"
        label_words = [w for w in re.split(r"\s+", label) if len(w) >= 4]
        if label_words and all(w in q for w in label_words):
            matches.append(node_id)
    return matches


def get_facts_for_node(graph: nx.DiGraph, node_id: str) -> List[Dict]:
    """Pull all outgoing and incoming 1-hop edges for a node and format
    them as structured fact dicts, ready to be turned into prompt text.
    """
    facts = []

    # Outgoing edges: e.g. T2DM -> TREATED_BY -> Metformin
    for _, target, data in graph.out_edges(node_id, data=True):
        facts.append({
            "subject": graph.nodes[node_id].get("label", node_id),
            "relation": data.get("relation"),
            "object": graph.nodes[target].get("label", target),
            "line": data.get("line", ""),
            "source": data.get("source_guideline", ""),
            "notes": data.get("notes", ""),
        })

    # Incoming edges: e.g. Metformin <- TREATED_BY <- T2DM
    for source, _, data in graph.in_edges(node_id, data=True):
        facts.append({
            "subject": graph.nodes[source].get("label", source),
            "relation": data.get("relation"),
            "object": graph.nodes[node_id].get("label", node_id),
            "line": data.get("line", ""),
            "source": data.get("source_guideline", ""),
            "notes": data.get("notes", ""),
        })

    return facts


def retrieve_graph_facts(question: str, graph: nx.DiGraph,
                          aliases: Dict[str, List[str]] = None) -> List[Dict]:
    """Full graph retrieval step: match entities, then pull their facts.
    De-duplicates repeated facts across multiple matched nodes.
    """
    matched = find_matching_nodes(question, graph, aliases)
    all_facts = []
    seen = set()

    for node_id in matched:
        for fact in get_facts_for_node(graph, node_id):
            key = (fact["subject"], fact["relation"], fact["object"])
            if key not in seen:
                seen.add(key)
                all_facts.append(fact)

    return all_facts


def format_fact(fact: Dict) -> str:
    """Turn one fact dict into a single readable line for the LLM prompt."""
    rel_readable = {
        "HAS_SYMPTOM": "has symptom",
        "TREATED_BY": "is treated by",
        "CONTRAINDICATED_FOR": "is contraindicated for",
        "RECOMMENDED_BY": "is recommended by",
    }.get(fact["relation"], fact["relation"])

    line = f"- {fact['subject']} {rel_readable} {fact['object']}"
    if fact.get("line"):
        line += f" ({fact['line']}-line)"
    if fact.get("source"):
        line += f" [source: {fact['source']}]"
    if fact.get("notes"):
        line += f" — {fact['notes']}"
    return line


if __name__ == "__main__":
    from graph_builder import load_graph_json
    import os

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    g = load_graph_json(os.path.join(here, "data", "graph.json"))

    test_q = "Is metformin safe for a patient with renal impairment?"
    facts = retrieve_graph_facts(test_q, g)
    print(f"Question: {test_q}\n")
    print("Matched facts:")
    for f in facts:
        print(format_fact(f))
