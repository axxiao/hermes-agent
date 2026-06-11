---
name: knowledge-graph-builder
description: "Use when building cross-document knowledge graphs from text sources, analyzing cross-session entity or concept relationships in agent conversation history, querying past sessions by named entity or TF-IDF concept similarity, or exploring typed entity/concept networks across a corpus. Triggers: what sessions mentioned X, have we talked about Y before, find related sessions, build a graph from documents, cross-document entity overlap."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [knowledge-graph, nlp, spacy, networkx, tfidf, entity-extraction, session-search, cross-document]
    related_skills: [corpus-graph-analysis, session-graph-query, jupyter-live-kernel]
---

# Knowledge Graph Builder

Build cross-document knowledge graphs from free text — extract named entities via spaCy NER, surface distinctive concepts via TF-IDF, and construct typed NetworkX graphs with cross-document edges.

## Overview

The workflow takes raw text (books, articles, agent sessions) and produces:
- **Typed nodes**: `document`, `entity`, `concept`
- **Typed edges**: `contains`, `has_concept`, `same_entity`, `concept_bridge`
- **Analysis**: most-connected entities, bridging concepts, closest document pairs

The same pipeline works for both document corpora and agent session history.

## When to Use

- Building a knowledge graph from a book, article, or text corpus
- Finding cross-document entity overlap (same character/place appearing in multiple texts)
- Querying agent session history: "what sessions mentioned X", "has this come up before"
- Finding conceptually similar sessions without exact keyword matches
- Surfacing the most "bridging" concepts that connect otherwise unrelated documents

**Do NOT use for:**
- Simple keyword search (use `session_search` or `grep` instead)
- Full-text search (use SQLite FTS5 against `state.db`)
- Real-time document ingestion (batch workflow — not streaming)

## Setup

### Dependencies

```bash
# Create a dedicated venv (recommended)
python -m venv ~/.knowledge-graph-builder/.venv
source ~/.knowledge-graph-builder/.venv/bin/activate

# Core deps
pip install spacy networkx scipy
python -m spacy download en_core_web_sm
```

### Hermes Session DB Access

The session graph builder reads from `~/.hermes/state.db` (not `~/.hermes/sessions/sessions.db` which is nearly empty).

```python
DB_PATH = os.path.expanduser("~/.hermes/state.db")
```

## Workflow

### 1. Source Acquisition

**Project Gutenberg** (public domain):
```
URL pattern: https://www.gutenberg.org/files/{id}/{id}-0.txt
Fallback:    https://www.gutenberg.org/files/{id}/{id}.txt
```
Always verify: `head -3 downloaded.txt` should show book text, not HTML.

**Clarkesworld Magazine** (Chinese SF translations):
```
Base: https://clarkesworldmagazine.com/tag/chinese-translation/
URL:  https://clarkesworldmagazine.com/{author_slug}_{mm}_{yy}/
```

**General download** (blocks HTML redirects):
```python
import urllib.request
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as r:
    content = r.read()
if content.startswith(b'<!DOCTYPE') or b'<html' in content[:200]:
    # Wrong URL — try alternative pattern
```

### 2. Text Preprocessing

Strip Gutenberg boilerplate:
```python
start = text.find('*** START OF')
if start == -1: start = text.find('Project Gutenberg')
end = text.find('*** END OF')
if end == -1: end = text.find('End of the Project Gutenberg')
text = text[start:end]
```

### 3. Entity Extraction (spaCy NER)

```python
import spacy
nlp = spacy.load("en_core_web_sm")
nlp.max_length = 2_000_000
doc = nlp(text[:1_000_000])  # cap for memory safety

ENTITY_TYPES = {'PERSON', 'GPE', 'LOC', 'FAC', 'ORG', 'PRODUCT', 'EVENT', 'WORK_OF_ART'}
SKIP_ENTITIES = {'I', 'He', 'She', 'They', 'It', 'We', 'The', 'There',
                 'Mr.', 'Mrs.', 'Dr.'}  # extend as needed

for ent in doc.ents:
    if ent.label_ not in ENTITY_TYPES:
        continue
    name = ent.text.strip().strip('"\'')
    if len(name) < 2 or len(name) > 60:
        continue
    if name in SKIP_ENTITIES:
        continue
    # store: name, label, context window (±80 chars)
```

### 4. Concept Extraction (TF-IDF)

```python
from collections import Counter
import math

# Per-document raw frequency
def extract_concepts(text, top_n=80):
    doc = nlp(text)
    freq = Counter()
    for tok in doc:
        if (tok.pos_ in {'NOUN', 'ADJ'}
                and tok.has_vector
                and len(tok.text) > 4
                and not tok.is_stop
                and not tok.is_punct
                and tok.text[0].islower()):
            freq[tok.text.lower()] += 1
    return dict(freq.most_common(top_n))

# IDF across corpus
num_docs = len(all_docs)
idf = {word: math.log(num_docs / len(docs_containing)) for word, docs_containing in cross_word.items()}
# TF-IDF weighted score per doc
tfidf[doc_id] = {w: (freq/total) * idf[w] for w, freq in concepts.items() if w in idf}
```

> **Always use TF-IDF**, not raw frequency. "little" appears in every Victorian novel — raw counts are useless. TF-IDF surfaces distinctive concepts.

### 5. Build NetworkX Graph

```python
import networkx as nx
G = nx.DiGraph()

# Document nodes
G.add_node(doc_id, type='document', title=title, source=source)

# Entity nodes
G.add_node(entity_id, type='entity', name=name, label=label, document=doc_id)
G.add_edge(doc_id, entity_id, rel='contains')

# Same-entity cross-document edges
for name, occurrences in cross_entity.items():
    nodes = [f"ENT:{doc_id}:{name}" for doc_id, _, _ in occurrences if f"ENT:{doc_id}:{name}" in G]
    for i in range(len(nodes)):
        for j in range(i+1, len(nodes)):
            G.add_edge(nodes[i], nodes[j], rel='same_entity', name=name)

# Concept nodes + session-concept edges
for word, docs in cross_concept.items():
    G.add_node(f"CONCEPT:{word}", type='concept', word=word,
               documents=sorted(docs), bridge_count=len(docs))
    for doc_id in docs:
        if doc_id in G:
            G.add_edge(doc_id, f"CONCEPT:{word}", rel='has_concept')

# Cross-document concept similarity edges (TF-IDF cosine-like)
for (d1, d2), score in session_similarities.items():
    if score > 0:
        G.add_edge(d1, d2, rel='concept_bridge', similarity=round(score, 6))
```

### 6. Analysis Queries

```python
# Shortest path between two entities
nx.shortest_path(G, entity_a, entity_b)

# Most connected documents (by entity + concept degree)
sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)[:10]

# Top bridging concepts (appear across most documents)
sorted([n for n in G if G.nodes[n].get('type') == 'concept'],
       key=lambda n: G.nodes[n].get('bridge_count', 0), reverse=True)[:20]

# Closest document pairs by concept similarity
sorted(session_similarities.items(), key=lambda x: -x[1])[:10]
```

## Hermes Session History Graphs

The same pipeline applies to agent session history in `~/.hermes/state.db`. See `references/hermes-session-db.md` for the complete pattern including DB schema, entity/concept extraction, cron setup, and expected scale.

**Quick setup for session graphs:**
```bash
# 1. Create venv
python -m venv ~/.knowledge-graph-builder/.venv
source ~/.knowledge-graph-builder/.venv/bin/activate
pip install spacy networkx scipy
python -m spacy download en_core_web_sm

# 2. Full rebuild
python skills/knowledge-graph-builder/scripts/build_session_graph.py

# 3. Set up daily cron (auto: incremental Mon-Sat, full rebuild Sunday)
# Cron job: no_agent=True, script=update_session_graph.sh, schedule="0 9 * * *"
```

## Common Pitfalls

1. **Wrong book downloads from Gutenberg**: Always check `head -3` — some PG IDs point to license pages, not the actual text. Small files (< 50KB) for known-long books = wrong content.

2. **HTML redirects**: Many "text" URLs actually return HTML. Check for `<!DOCTYPE` or `<html` in the first 200 bytes before processing.

3. **spaCy memory limits**: Full novels can exceed the default `max_length`. Set `nlp.max_length = 2_000_000` before processing.

4. **spaCy transitive deps**: `spacy download` fails if `click` isn't installed. Run `pip install click` first, then retry.

5. **Raw concept frequency is misleading**: "little", "great", "night" appear in every Victorian novel. Always use TF-IDF weighting to surface distinctive concepts.

6. **Entity noise from capitalisation**: spaCy NER on 19th-century prose produces false positives: "I." (chapter number), "fed" (river), "Nature" (capitalised common noun). Filter aggressively — expect ~50% noise.

7. **scipy needed for layout**: `nx.spring_layout` silently imports scipy. Without it, the visualization builder crashes. Fix: `pip install scipy`.

8. **NetworkX node-link attribute loss**: `nx.node_link_data(G)` outputs nodes with `id` as the key. When re-reading, entity lookups via `nd.get("name", "")` may return empty if the attribute wasn't explicitly set. Always supply a fallback.

9. **`sessions/sessions.db` is empty**: The real session store is `~/.hermes/state.db`. The other path is nearly empty — don't use it.

10. **Tool messages dominate volume**: The longest messages in session history are tool output (~50–51K chars), not user text. Extract entities from user + assistant messages only.

## File Locations

| File | Path | Purpose |
|------|------|---------|
| Main skill | `skills/knowledge-graph-builder/SKILL.md` | This file |
| Session DB schema | `references/hermes-session-db.md` | state.db reference + graph pattern |
| Full builder | `scripts/build_session_graph.py` | Full rebuild from scratch |
| Incremental updater | `scripts/update_session_graph.py` | Daily cron-friendly updater |
| Cron wrapper | `scripts/update_session_graph.sh` | Silence-filtering wrapper for cron |
| Visualization template | `templates/viz_template.html` | D3.js force-directed HTML template |

Graph output (written to `~/.sessions_graph/`):
- `sessions_graph.json` — node-link graph (NetworkX → JSON)
- `sessions_graph_stats.txt` — stats report
- `sessions_graph_visualization.html` — interactive D3.js viz

## See Also

- `session-graph-query` — query the session knowledge graph from within agent conversations (entity/concept search, session similarity, cross-session entity tracking)
- `corpus-graph-analysis` (data-science) — overlapping skill for building knowledge graphs from Gutenberg books and Clarkesworld articles
- `jupyter-live-kernel` (data-science) — interactive Python exploration for graph analysis