#!/usr/bin/env python3
"""
Incremental Session Graph Updater
Updates the session graph with only new/modified sessions since last build.

Usage:
    python update_session_graph.py          # incremental
    python update_session_graph.py --full   # full rebuild
    python update_session_graph.py --auto   # auto: Sun=full, else incremental

The --auto mode is designed for cron: it produces no output when 0 new sessions.
"""

import argparse
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import spacy

DB_PATH = os.path.expanduser("~/.hermes/state.db")
OUT_DIR = Path.home() / ".sessions_graph"
GRAPH_OUT = OUT_DIR / "sessions_graph.json"
STATS_OUT = OUT_DIR / "sessions_graph_stats.txt"
VIZ_OUT = OUT_DIR / "sessions_graph_visualization.html"
TS_FILE = OUT_DIR / ".last_build_timestamp"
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


def extract_entities(nlp, text: str, session_id: str):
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


def extract_concepts(nlp, text: str, session_id: str, top_n: int = 80):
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


def load_existing_graph():
    if not GRAPH_OUT.exists():
        return None
    with open(GRAPH_OUT) as f:
        return json.load(f)


def get_all_sessions(conn):
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, title, source, started_at, ended_at,
               input_tokens, output_tokens, message_count
        FROM sessions ORDER BY started_at
        """
    )
    return cur.fetchall()


def build_viz(G, pos):
    if not TMPL.exists():
        return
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
    with open(VIZ_OUT, "w") as f:
        f.write(html)


def main():
    parser = argparse.ArgumentParser(description="Update session knowledge graph")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--full", action="store_true", help="Full rebuild from scratch"
    )
    group.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect: Sunday = full rebuild, else incremental",
    )
    args = parser.parse_args()

    # Auto-detect: Sunday = full rebuild
    full_rebuild = args.full
    if args.auto:
        full_rebuild = time.localtime().tm_wday == 6  # 0=Mon, 6=Sun

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    sessions = get_all_sessions(conn)
    print(f"Loaded {len(sessions)} sessions")

    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 2_000_000

    if full_rebuild:
        # Run the full builder as a module
        import runpy
        import sys

        builder_path = Path(__file__).parent / "build_session_graph.py"
        print("Full rebuild requested — delegating to build_session_graph.py")
        runpy.run_path(str(builder_path), run_name="__main__")
        return

    # --- Incremental update ---
    last_ts = 0.0
    if TS_FILE.exists():
        last_ts = float(TS_FILE.read_text().strip())

    new_sessions = [
        row
        for row in sessions
        if row["started_at"] and row["started_at"] > last_ts
    ]
    print(f"New sessions since last run: {len(new_sessions)}")

    if not new_sessions:
        # Silent exit — nothing to do
        print("No new sessions. Exiting silently.")
        return

    # Load existing graph
    graph_data = load_existing_graph()
    if graph_data is None:
        print("No existing graph — falling back to full rebuild")
        import runpy

        builder_path = Path(__file__).parent / "build_session_graph.py"
        runpy.run_path(str(builder_path), run_name="__main__")
        return

    G = nx.node_link_graph(graph_data)

    # Index existing sessions in graph
    existing_sessions = {
        n for n in G if G.nodes[n].get("type") == "session"
    }
    new_session_ids = set()

    all_concepts = {}
    entity_index = defaultdict(list)
    concept_sessions = defaultdict(set)

    for row in new_sessions:
        sid = row["id"]
        title = row["title"] or sid
        text = extract_session_text(conn, sid)
        if not text.strip():
            print(f"  [skip] {sid}")
            continue
        print(f"  Processing: {title[:50]}")
        entities = extract_entities(nlp, text, sid)
        concepts = extract_concepts(nlp, text, sid)

        G.add_node(
            sid,
            type="session",
            title=title,
            source=row["source"],
            started_at=row["started_at"],
            message_count=row["message_count"],
        )
        new_session_ids.add(sid)
        all_concepts[sid] = concepts

        for e in entities:
            nid = f"ENT:{sid}:{e['name']}"
            G.add_node(nid, type="entity", name=e["name"], label=e["label"], session=sid)
            G.add_edge(sid, nid, rel="contains")
            entity_index[e["name"]].append((sid, e["context"], e["label"]))

        for word in concepts:
            concept_sessions[word].add(sid)

    # Add same_entity edges
    cross_entity = {k: v for k, v in entity_index.items() if len(v) > 1}
    for name, occurrences in cross_entity.items():
        ent_nodes = [
            f"ENT:{sid}:{name}"
            for sid, _, _ in occurrences
            if f"ENT:{sid}:{name}" in G
        ]
        for i in range(len(ent_nodes)):
            for j in range(i + 1, len(ent_nodes)):
                G.add_edge(ent_nodes[i], ent_nodes[j], rel="same_entity", name=name)

    # Add concept nodes + edges + concept_bridge edges
    cross_concept = {k: v for k, v in concept_sessions.items() if len(v) > 1}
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

    # Recompute concept_bridge edges for ALL sessions (simpler than partial update)
    # Collect concepts from ALL sessions in graph, not just new ones
    graph_sessions = [n for n in G if G.nodes[n].get("type") == "session"]
    graph_all_concepts = {}
    graph_concept_sessions = defaultdict(set)

    for gsid in graph_sessions:
        if gsid in all_concepts:
            graph_all_concepts[gsid] = all_concepts[gsid]
        else:
            text = extract_session_text(conn, gsid)
            if text.strip():
                c = extract_concepts(nlp, text, gsid)
                graph_all_concepts[gsid] = c
                for word in c:
                    graph_concept_sessions[word].add(gsid)

    # Cross-concept from all sessions
    for word, sessions_set in graph_concept_sessions.items():
        if len(sessions_set) > 1:
            for sid in sessions_set:
                if sid not in concept_node_map.get(word, ""):
                    if word in concept_node_map:
                        if sid in G:
                            G.add_edge(
                                sid, concept_node_map[word], rel="has_concept"
                            )

    num_sessions = len(graph_all_concepts)
    if num_sessions > 0:
        idf = {
            w: math.log(num_sessions / len(s))
            for w, s in graph_concept_sessions.items()
        }
        tfidf_per_session = {}
        for sid, concepts in graph_all_concepts.items():
            total = sum(concepts.values())
            if total == 0:
                continue
            tfidf_per_session[sid] = {
                w: (f / total) * idf[w] for w, f in concepts.items() if w in idf
            }

        session_sim = defaultdict(float)
        for word, sessions_set in graph_concept_sessions.items():
            slist = sorted(sessions_set)
            for i in range(len(slist)):
                for j in range(i + 1, len(slist)):
                    s1, s2 = slist[i], slist[j]
                    w1 = tfidf_per_session.get(s1, {}).get(word, 0)
                    w2 = tfidf_per_session.get(s2, {}).get(word, 0)
                    session_sim[(s1, s2)] += (w1 + w2) / 2

        # Remove old concept_bridge edges and add new
        edges_to_remove = [
            (u, v)
            for u, v, d in G.edges(data=True)
            if d.get("rel") == "concept_bridge"
        ]
        G.remove_edges_from(edges_to_remove)

        for (s1, s2), score in session_sim.items():
            if score > 0:
                G.add_edge(s1, s2, rel="concept_bridge", similarity=round(score, 6))

    # Save
    with open(TS_FILE, "w") as f:
        f.write(str(time.time()))

    graph_data = nx.node_link_data(G)
    with open(GRAPH_OUT, "w") as f:
        json.dump(graph_data, f, indent=2)

    print(
        f"Graph updated -> {GRAPH_OUT} "
        f"({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)"
    )


if __name__ == "__main__":
    main()