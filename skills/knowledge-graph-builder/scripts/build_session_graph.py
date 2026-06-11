#!/usr/bin/env python3
"""
Session Knowledge Graph Builder
Builds a cross-session knowledge graph from Hermes state.db.
Extracts entities (spaCy NER) + concepts (TF-IDF), connects sessions
via shared entities and concept-bridge edges.

Usage:
    python build_session_graph.py [--output DIR]

Output: sessions_graph.json, sessions_graph_stats.txt, sessions_graph_visualization.html
"""

import argparse
import json
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import spacy

DB_PATH = os.path.expanduser("~/.hermes/state.db")
OUT_DIR = Path.home() / ".sessions_graph"
GRAPH_OUT = OUT_DIR / "sessions_graph.json"
STATS_OUT = OUT_DIR / "sessions_graph_stats.txt"
VIZ_OUT = OUT_DIR / "sessions_graph_visualization.html"
SKILL_DIR = Path(__file__).parent.parent
TMPL = SKILL_DIR / "templates" / "viz_template.html"

ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART"}
SKIP_ENTITIES = {
    "I", "He", "She", "They", "It", "We", "The", "There",
    "Mr.", "Mrs.", "Dr.", "Alex", "Tuobi", "Hermes",
}


def clean_entity(text: str) -> str:
    t = text.strip().strip('"\u300c\u300d\u300e\u300f""\'()（）')
    t = re.sub(r"\s+", " ", t)
    return t


def extract_entities(text: str, session_id: str):
    doc = nlp(text[:1_000_000])
    entities = []
    seen = set()
    for ent in doc.ents:
        if ent.label_ not in ENTITY_TYPES:
            continue
        name = clean_entity(ent.text)
        if len(name) < 2 or len(name) > 60:
            continue
        if name in SKIP_ENTITIES:
            continue
        if not any(c.isalpha() for c in name):
            continue
        key = (name, session_id)
        if key not in seen:
            seen.add(key)
            start = max(0, ent.start_char - 80)
            end = min(len(text), ent.end_char + 80)
            ctx = text[start:end].replace("\n", " ").strip()
            entities.append(
                {"name": name, "label": ent.label_, "session": session_id, "context": ctx}
            )
    return entities


def extract_concepts(text: str, session_id: str, top_n: int = 80):
    doc = nlp(text[:1_000_000])
    freq = Counter()
    for tok in doc:
        if (
            tok.pos_ in {"NOUN", "ADJ"}
            and tok.has_vector
            and len(tok.text) > 4
            and not tok.is_stop
            and not tok.is_punct
            and tok.text[0].islower()
        ):
            freq[tok.text.lower()] += 1
    return dict(freq.most_common(top_n))


def extract_session_text(conn, session_id: str) -> str:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT content FROM messages
        WHERE session_id = ? AND role IN ('user','assistant') AND content IS NOT NULL
        ORDER BY timestamp
        """,
        (session_id,),
    )
    return " ".join(row[0] for row in cur.fetchall())


def js_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def build_viz(G, pos):
    session_nodes = [n for n in G if G.nodes[n].get("type") == "session"]
    concept_nodes = [n for n in G if G.nodes[n].get("type") == "concept"]
    entity_nodes = [n for n in G if G.nodes[n].get("type") == "entity"]

    def node_json(nid):
        nd = G.nodes[nid]
        x, y = pos[nid]
        t = nd.get("type", "")
        base = f'"id":"{nid}","x":{x:.4f},"y":{y:.4f}'
        if t == "session":
            title = js_escape(nd.get("title", nid)[:50])
            source = js_escape(nd.get("source", "") or "")
            mc = nd.get("message_count", 0) or 0
            return f'{{"type":"session","title":"{title}","source":"{source}","msgCount":{mc},{base}}}'
        elif t == "concept":
            word = js_escape(nd.get("word", nid))
            slist = json.dumps(nd.get("sessions", []))
            return f'{{"type":"concept","word":"{word}","sessions":{slist},{base}}}'
        else:
            name = js_escape(nd.get("name", nid))
            lbl = js_escape(nd.get("label", ""))
            return f'{{"type":"entity","name":"{name}","label":"{lbl}",{base}}}'

    session_json = ",\n  ".join(node_json(n) for n in session_nodes)
    concept_json = ",\n  ".join(node_json(n) for n in concept_nodes)
    entity_json = ",\n  ".join(node_json(n) for n in entity_nodes)

    edge_list = []
    for u, v, d in G.edges(data=True):
        rel = js_escape(d.get("rel", ""))
        sim = d.get("similarity", 0)
        edge_list.append(f'{{"source":"{u}","target":"{v}","rel":"{rel}","sim":{sim}}}')
    edge_json = ",\n  ".join(edge_list)

    if not TMPL.exists():
        print(f"WARNING: template not found at {TMPL}")
        return

    html = TMPL.read_text()
    meta = (
        f"{len(session_nodes)} sessions \u00b7 {len(concept_nodes)} concepts "
        f"\u00b7 {len(entity_nodes)} entities \u00b7 {G.number_of_edges()} edges"
    )
    html = html.replace("--META--", meta)
    html = html.replace(
        "--NODES--", session_json + ",\n  " + concept_json + ",\n  " + entity_json
    )
    html = html.replace("--EDGES--", edge_json)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(VIZ_OUT, "w") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser(description="Build session knowledge graph")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT_DIR,
        help=f"Output directory (default: {OUT_DIR})",
    )
    args = parser.parse_args()

    print("Loading spaCy en_core_web_sm...")
    global nlp
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 2_000_000

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, title, source, started_at, ended_at,
               input_tokens, output_tokens, message_count
        FROM sessions ORDER BY started_at
        """
    )
    sessions = cur.fetchall()
    print(f"Loaded {len(sessions)} sessions")

    all_entities = {}
    all_concepts = {}
    entity_index = defaultdict(list)
    concept_sessions = defaultdict(set)
    session_stats = {}

    for row in sessions:
        sid = row["id"]
        title = row["title"] or sid
        text = extract_session_text(conn, sid)
        if not text.strip():
            print(f"  [skip] {sid}")
            continue
        print(f"  Processing: {title[:50]}")
        entities = extract_entities(text, sid)
        concepts = extract_concepts(text, sid)
        all_entities[sid] = entities
        all_concepts[sid] = concepts
        for e in entities:
            entity_index[e["name"]].append((sid, e["context"], e["label"]))
        for word in concepts:
            concept_sessions[word].add(sid)
        session_stats[sid] = {
            "title": title,
            "source": row["source"],
            "started_at": row["started_at"],
            "message_count": row["message_count"],
            "entity_count": len(entities),
            "concept_count": len(concepts),
            "char_count": len(text),
        }

    cross_entity = {k: v for k, v in entity_index.items() if len(v) > 1}
    cross_concept = {k: v for k, v in concept_sessions.items() if len(v) > 1}
    print(f"\nEntities in 2+ sessions: {len(cross_entity)}")
    print(f"Concepts in 2+ sessions: {len(cross_concept)}")

    print("\nBuilding NetworkX graph...")
    G = nx.DiGraph()

    for sid, stats in session_stats.items():
        G.add_node(
            sid,
            type="session",
            title=stats["title"],
            source=stats["source"],
            started_at=stats["started_at"],
            message_count=stats["message_count"],
        )

    for sid, entities in all_entities.items():
        for e in entities:
            nid = f"ENT:{sid}:{e['name']}"
            G.add_node(
                nid,
                type="entity",
                name=e["name"],
                label=e["label"],
                session=sid,
            )
            G.add_edge(sid, nid, rel="contains")

    for name, occurrences in cross_entity.items():
        ent_nodes = [
            f"ENT:{sid}:{name}"
            for sid, _, _ in occurrences
            if f"ENT:{sid}:{name}" in G
        ]
        for i in range(len(ent_nodes)):
            for j in range(i + 1, len(ent_nodes)):
                G.add_edge(ent_nodes[i], ent_nodes[j], rel="same_entity", name=name)

    concept_node_map = {}
    for word, sessions_set in cross_concept.items():
        nid = f"CONCEPT:{word}"
        G.add_node(
            nid,
            type="concept",
            word=word,
            sessions=sorted(sessions_set),
            bridge_count=len(sessions_set),
        )
        concept_node_map[word] = nid

    for word, sessions_set in cross_concept.items():
        for sid in sessions_set:
            if sid in G:
                G.add_edge(sid, concept_node_map[word], rel="has_concept")

    # TF-IDF similarity between sessions
    num_sessions = len(all_concepts)
    idf = {w: math.log(num_sessions / len(s)) for w, s in cross_concept.items()}

    tfidf_per_session = {}
    for sid, concepts in all_concepts.items():
        total = sum(concepts.values())
        if total == 0:
            continue
        tfidf_per_session[sid] = {
            w: (f / total) * idf[w] for w, f in concepts.items() if w in idf
        }

    session_sim = defaultdict(float)
    for word, sessions_set in cross_concept.items():
        slist = sorted(sessions_set)
        for i in range(len(slist)):
            for j in range(i + 1, len(slist)):
                s1, s2 = slist[i], slist[j]
                w1 = tfidf_per_session.get(s1, {}).get(word, 0)
                w2 = tfidf_per_session.get(s2, {}).get(word, 0)
                session_sim[(s1, s2)] += (w1 + w2) / 2

    for (s1, s2), score in session_sim.items():
        if score > 0:
            G.add_edge(s1, s2, rel="concept_bridge", similarity=round(score, 6))

    # Stats report
    stats = []
    stats.append("SESSIONS GRAPH -- STATS REPORT")
    stats.append("=" * 50)
    stats.append(f"Nodes: {G.number_of_nodes()}")
    n_entity = len([n for n in G if G.nodes[n].get("type") == "entity"])
    n_concept = len([n for n in G if G.nodes[n].get("type") == "concept"])
    stats.append(
        f"  Session nodes: {len([n for n in G if G.nodes[n].get('type') == 'session'])}"
    )
    stats.append(f"  Entity nodes:  {n_entity}")
    stats.append(f"  Concept nodes: {n_concept}")
    stats.append(f"Edges: {G.number_of_edges()}")
    stats.append("")

    session_degrees = {
        n: G.degree(n)
        for n in G
        if G.nodes[n].get("type") == "session"
    }
    stats.append("TOP 15 MOST CONNECTED SESSIONS:")
    for nid, deg in sorted(session_degrees.items(), key=lambda x: -x[1])[:15]:
        title = G.nodes[nid].get("title", nid)[:50]
        stats.append(f"  [{deg:3d} deg] {title}")

    top_concepts = sorted(
        [n for n in G if G.nodes[n].get("type") == "concept"],
        key=lambda n: G.nodes[n].get("bridge_count", 0),
        reverse=True,
    )[:20]
    stats.append("\nTOP 20 BRIDGING CONCEPTS:")
    for nid in top_concepts:
        nd = G.nodes[nid]
        stats.append(f"  {nd.get('word'):<28} -> {nd.get('bridge_count'):2d} sessions")

    stats.append("\nTOP 15 CROSS-SESSION ENTITIES:")
    for name, occ in sorted(cross_entity.items(), key=lambda x: -len(x[1]))[:15]:
        sids = [s[0] for s in occ]
        stats.append(f"  {name:<30} ({len(occ)} sessions)")
        stats.append(f"    -> {', '.join(sids[:5])}{'...' if len(sids)>5 else ''}")

    stats.append("\nTOP 10 SESSION PAIRS (concept similarity):")
    for (s1, s2), score in sorted(session_sim.items(), key=lambda x: -x[1])[:10]:
        t1 = session_stats.get(s1, {}).get("title", s1)[:30]
        t2 = session_stats.get(s2, {}).get("title", s2)[:30]
        stats.append(f"  {score:.4f}  {t1}  <->  {t2}")

    for line in stats:
        print(line)

    with open(STATS_OUT, "w") as f:
        f.write("\n".join(stats))
    print(f"\nStats -> {STATS_OUT}")

    graph_data = nx.node_link_data(G)
    with open(GRAPH_OUT, "w") as f:
        json.dump(graph_data, f, indent=2)
    print(f"Graph -> {GRAPH_OUT}")

    # Update timestamp
    import time

    ts_file = OUT_DIR / ".last_build_timestamp"
    with open(ts_file, "w") as f:
        f.write(str(time.time()))

    # Visualization
    print("\nComputing layout (requires scipy)...")
    try:
        pos = nx.spring_layout(G, k=1.5, iterations=100, seed=42)
    except Exception:
        try:
            pos = nx.kamada_kawai_layout(G)
        except Exception as e:
            print(f"Layout failed: {e}")
            pos = None

    if pos:
        build_viz(G, pos)
        print(f"Viz   -> {VIZ_OUT}")

    print("\nDone.")


if __name__ == "__main__":
    main()