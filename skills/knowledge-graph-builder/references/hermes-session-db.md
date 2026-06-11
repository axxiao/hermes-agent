# Hermes Session DB — Schema & Graph Extraction Pattern

## DB Location

```
~/.hermes/state.db   ← main session store
                        (NOT ~/.hermes/sessions/sessions.db which is nearly empty)
```

Also: `~/.hermes/kanban.db` (kanban cards).

## Schema (state.db)

### `sessions` table

| Column | Type | Notes |
|--------|------|-------|
| `id` | TEXT | Format: `YYYYMMDD_HHMMSS_XXXXXX` |
| `source` | TEXT | `cli`, `telegram`, `cron` |
| `user_id` | TEXT | User identifier |
| `model` | TEXT | e.g. `minimaxai/minimax-m2.7` |
| `title` | TEXT | Auto-titled session subject (~65% of sessions have titles) |
| `started_at` | REAL | Unix timestamp |
| `ended_at` | REAL | Unix timestamp |
| `end_reason` | TEXT | `new_session`, `session_reset`, `cli_close`, `compression`, `cron_complete` |
| `message_count` | INTEGER | |
| `tool_call_count` | INTEGER | |
| `input_tokens` / `output_tokens` | INTEGER | |
| `billing_provider` | TEXT | `nvidia`, `openrouter`, `None` |
| `estimated_cost_usd` / `actual_cost_usd` | REAL | Often NULL — don't rely on these |
| `parent_session_id` | TEXT | For continuation threads |
| `handoff_state` / `handoff_platform` | TEXT | Cross-platform handoff tracking |

### `messages` table

| Column | Type | Notes |
|--------|------|-------|
| `id` | INTEGER | Primary key |
| `session_id` | TEXT | FK to sessions.id |
| `role` | TEXT | `user`, `assistant`, `tool`, `session_meta` |
| `content` | TEXT | Message text. Tool messages dominate — longest ~50–51K chars |
| `tool_calls` | TEXT | JSON of tool calls made |
| `tool_name` | TEXT | |
| `timestamp` | REAL | |
| `token_count` | INTEGER | |
| `finish_reason` | TEXT | |
| `reasoning` / `reasoning_content` | TEXT | Extended thinking if present |

Full-text search available via `messages_fts` (FTS5) and `messages_fts_trigram` tables.

### Typical Scale

- ~58 sessions over 17 days (~3.4 sessions/day)
- 3,611 messages / 58 sessions ≈ 62 messages/session average
- 319 user messages total (~16% of all messages)
- Well-suited for knowledge graph: distinct project threads, named entities, recurring concepts

## Graph Extraction Pattern

### Node Types

| Node type | Source | Example |
|-----------|--------|---------|
| `session` | sessions table | `20260609_091414_ec5185c4` |
| `entity` | spaCy NER on user+assistant messages | People, projects, tools |
| `concept` | TF-IDF over message text | Topics, recurring terms |

### Edge Types

| Edge | Source |
|------|--------|
| `contains` — session → entity | spaCy NER in that session's messages |
| `has_concept` — session → concept | TF-IDF concept in that session |
| `same_entity` — entity → entity | Same entity appears in multiple sessions |
| `concept_bridge` — session ↔ session | TF-IDF concept similarity |

### Topic Heuristics (58-session corpus)

```
powerball     → powerball, numbers, draw, game, thursday
backup        → backup, exfat, tf card, usb, mount
robot-arm     → robot, gripper, servo, freecad, macro
sf-graph      → graph, concept, cross-corpora
personal      → han, bali, family, charlotte, salley
model-config  → model, openrouter, nvidia, minimax
troubleshoot  → fix, failed, error, mount, ext4
```

### Session DB Quirks

- `sessions/sessions.db` is nearly empty — don't use it. The real store is `state.db`.
- Cost columns often NULL — don't rely on them for filtering.
- `end_reason` is NULL for ~15% of sessions (session was likely still active when captured).
- Tool messages dominate content volume — extract entities from user + assistant text only, not tool output.

## Automatic Updates (Cron)

The graph updates daily at 9am AEST via a `no_agent` cron job (watchdog pattern — no LLM tokens wasted):

- **Mon–Sat**: `update_session_graph.py --auto` → incremental (only new sessions)
- **Sunday**: `update_session_graph.py --auto` → full rebuild (auto-detected)
- **Silent when nothing changed** — 0 new sessions produces no output
- **Failed runs produce an error alert** automatically

### Script Stack

```
cron (no_agent=True)
  → scripts/update_session_graph.sh (wrapper, filters silence)
    → scripts/update_session_graph.py --auto
```

### State Tracking

`~/.sessions_graph/.last_build_timestamp` — Unix timestamp of most recent session processed.

### Manual Triggers

```bash
source ~/.knowledge-graph-builder/.venv/bin/activate

python skills/knowledge-graph-builder/scripts/update_session_graph.py        # incremental
python skills/knowledge-graph-builder/scripts/update_session_graph.py --full # full rebuild
python skills/knowledge-graph-builder/scripts/update_session_graph.py --auto # auto-detect day
```

## Output Files

All written to `~/.sessions_graph/`:

| File | Source | Updated by |
|------|--------|------------|
| `sessions_graph.json` | Full graph (node-link JSON) | Cron daily |
| `sessions_graph_stats.txt` | Stats report | Full rebuild only |
| `sessions_graph_visualization.html` | Interactive D3.js viz | Full rebuild only |
| `.last_build_timestamp` | Build cursor | Every run |

## See Also

- `build_session_graph.py` — full rebuild script
- `update_session_graph.py` — incremental updater with --auto mode
- `sf_graph` project at `~/sf_graph/` — parallel example of entity+concept extraction applied to books