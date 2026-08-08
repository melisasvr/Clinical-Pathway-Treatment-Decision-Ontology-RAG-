"""
graph_builder.py
-----------------
Loads the hand-curated ontology.csv into an in-memory NetworkX directed graph.
No database, no server the whole graph lives in RAM as plain Python objects.

CSV schema (data/ontology.csv):
    condition, relation, target, target_type, line, source_guideline, notes

Each row becomes one directed edge: condition -> target, labeled with `relation`.
Node "type" (Condition / Symptom / Treatment / PatientFactor / Guideline) is
inferred from context and stored as a node attribute for readability and filtering.
"""

import csv
import os
import networkx as nx

CONDITION_TYPE = "Condition"


def load_ontology_csv(csv_path: str) -> nx.DiGraph:
    """Read the ontology CSV and build a directed graph.

    Edge attributes: relation, line (first/second/third or empty), source_guideline, notes
    Node attributes: type (Condition/Symptom/Treatment/PatientFactor/Guideline), label
    """
    graph = nx.DiGraph()

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            condition = row["condition"].strip()
            target = row["target"].strip()
            relation = row["relation"].strip()
            target_type = row["target_type"].strip()
            line = row.get("line", "").strip()
            source = row.get("source_guideline", "").strip()
            notes = row.get("notes", "").strip()

            # Ensure the source node exists and is typed as Condition
            # (unless it was already added as something else via a prior row,
            # e.g. "Metformin" appears both as a target and later as a source
            # of a CONTRAINDICATED_FOR / RECOMMENDED_BY edge).
            if condition not in graph:
                graph.add_node(condition, type=CONDITION_TYPE, label=_prettify(condition))
            elif "type" not in graph.nodes[condition]:
                graph.nodes[condition]["type"] = CONDITION_TYPE

            if target not in graph:
                graph.add_node(target, type=target_type, label=_prettify(target))

            graph.add_edge(
                condition,
                target,
                relation=relation,
                line=line,
                source_guideline=source,
                notes=notes,
            )

    return graph


def _prettify(node_id: str) -> str:
    """Turn an internal ID like 'GLP1_Agonist' into a readable label."""
    return node_id.replace("_", " ")


def save_graph_json(graph: nx.DiGraph, out_path: str) -> None:
    """Persist the graph to disk as plain JSON (node-link format).
    This keeps the "database" as a single human-readable file.
    """
    data = nx.node_link_data(graph, edges="edges")
    import json

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_graph_json(in_path: str) -> nx.DiGraph:
    import json

    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data, edges="edges")


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(here, "data", "ontology.csv")
    out_path = os.path.join(here, "data", "graph.json")

    g = load_ontology_csv(csv_path)
    print(f"Loaded graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
    save_graph_json(g, out_path)
    print(f"Saved to {out_path}")
