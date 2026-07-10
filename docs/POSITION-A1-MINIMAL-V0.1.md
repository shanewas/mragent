# A1 Position: MRAgent-OSS v0.1 should be ~700 LOC, not ~7,000

> **One-line position:** Ship the CTC graph + retrieval loop + `mragent query` CLI.
> Nothing else. Everything in SPEC.md §3, §4, §7, §8 beyond that is a tax on the
> people who would otherwise use it.

This document argues against the bloat in SPEC.md. It is the **minimalist
counter-proposal** to the current spec, written as if it were going head-to-head
in front of a maintainer who has one weekend to ship.

---

## 1. The real anti-patterns — read the landscape brief again

A2's landscape brief (cited in SPEC.md §1) identifies five failure modes. Read
them carefully — **every single one of them was caused by the package trying to
be too many things at once.** The lesson is not "ship more surfaces." The lesson
is "pick one surface and ship it clean."

### Mem0: vendor pull killed trust, not features

Mem0's GitHub README still lists 60k stars and a "production memory layer" pitch.
What A2's brief flags is the *trajectory*: Mem0 became a hosted service first,
the SDK second, the self-host story last. The PyPI package is a thin wrapper that
defaults to `MEM0_API_KEY` if the env var is set. The repo is ~40% vendor demo
apps, ~20% managed-service plumbing, ~10% benchmarks that only run against the
managed API, and **maybe 15% actual core library**. If you fork Mem0 today you
are staring at FastAPI routes, billing integrations, and a vector-store adapter
matrix before you find the memory engine.

The lesson for us: **the moment we put `bench/` and `mcp_server.py` and four
adapters in the main package, we have started down that road.** The Python
import path `import mragent_oss` should not pull in MCP, LangGraph, Claude Code, or
LoCoMo data files. Period.

### A-MEM: died at the intersection of "research repo" and "library"

A-MEM (Agentic Memory, arXiv:2502.12110) had a genuinely novel idea — dynamic
memory note-linking — and the GitHub repo sat at <1k stars for two years while
the paper accumulated citations. Why? Because the repo tried to be a paper
artifact (full benchmark scripts, ablation studies, ablation configs, LaTeX
tables, a `notebooks/` directory with five Jupyter files) **and** a library
(vague `Memory` class with no public API contract, no versioning, no docs site).
You couldn't `pip install a-mem` and get something useful. You had to clone,
read the paper, run the eval scripts to understand what the function signatures
*meant*.

**A-MEM is the corpse that should be on our wall.** Our SPEC.md §4 puts
`bench/locomo.py`, `bench/longmemeval.py`, `bench/judge.py`, `bench/token_counter.py`
**in the main package**. That's the A-MEM move. Benchmarks are research
artifacts. They belong in a separate `mragent-bench` repo, with their own
release cadence, their own README, and their own 200MB of LoCoMo data sitting
on HuggingFace, not in the PyPI wheel.

### Letta: operational weight is death by a thousand Docker containers

Letta (formerly MemGPT) is the canonical example of a memory layer that
**absorbed the agent runtime**. Their repo is a FastAPI server, a Postgres
schema with 38 tables, a Docker Compose file, a React dashboard, a Turborepo
monorepo, an OAuth provider, and a managed-cloud offering. The actual *memory*
algorithm is maybe 12% of the codebase. Newcomers clone, run `docker compose
up`, hit a Postgres migration error, give up.

SPEC.md §3 already nails this: "Operational weight (Letta) → SQLite default, no
Docker required for v0.1." Good. But then SPEC.md §3 also proposes an MCP
server (`mragent serve --mcp`), which is *itself* operational weight — a stdio
daemon, JSON-RPC schema versioning, a separate launch path. And SPEC.md §4
proposes adapters that all become operational weight the moment any of them
breaks against an upstream framework update.

**The SQLite bar is not just "use SQLite for storage." It is "the entire
package has zero long-running processes, zero daemons, zero JSON-RPC surfaces,
zero adapter matrix."** The day we ship `mragent serve` is the day we have
crossed the Letta line, just on a smaller scale.

### Cognee: heavy ingest is the silent killer

Cognee's "knowledge graph memory" pitch sounds great. Then you read the ingest
pipeline: entity extraction, relation extraction, triple formation, ontology
alignment, graph consolidation, embedding per node, embedding per edge,
chunking, deduplication, plus an LLM call per stage. Ingesting 1000 documents
takes 40 minutes on a good day. Nobody uses it.

Our SPEC.md §2.2 is sane — 1 LLM call per dialogue (REWRITE) + 1 LLM call per
sample (EXTRACT_KEYWORD). That's not Cognee. **But the moment we ship a
benchmark harness in the main package, we are *demonstrating* ingest on
LoCoMo's 10-conversation dataset, and users will hit that ingest path on
real data and discover where the real cost is.** Ship benchmarks separately
so the main package's `ingest` is what users evaluate, not the bench harness.

### Hindsight: framework-bound is a feature ceiling

Hindsight ships only as a Hermes plugin. Adoption is bounded by Hermes adoption.
That's fine for them — it's their product. **It's not fine for us** if we want
to be the pluggable layer. SPEC.md §5 ("Pluggability bar") correctly says
`pip install mragent` must work without Claude Code, OpenCode, Hermes, or
LangGraph installed. Good. But SPEC.md §3 and §4 then proposes **shipping
adapters for all four of those in the main package**, which means the
`pyproject.toml` will declare all four as optional dependencies with `extras_require`,
and 50% of GitHub issues filed against v0.1 will be "the Claude Code adapter
broke when Anthropic shipped a new Claude Code version." That's not pluggable.
That's framework-bound in a different direction.

---

## 2. What "pluggable" actually means

SPEC.md uses "pluggable" in two contradictory ways:

1. **§1 pitch:** "Drops into any LLM agent: Claude Code, OpenCode, Hermes,
   LangGraph, raw Python." — implying we ship adapters for all of them.
2. **§5 bar:** "`pip install mragent` must work without any of these installed."
   — implying zero coupling.

These are not consistent. You can't ship first-party adapters for four
framework version trains *and* not couple to them. Pick one:

- **(A) Ship adapters →** declare them as extras, accept the version-pin tax,
  accept the issue traffic, accept that "pluggable" means "pluggable if you use
  one of the four frameworks we like."
- **(B) Ship a library →** make `import mragent_oss; mragent.Memory(...)` work
  anywhere Python runs. Frameworks integrate in 30 lines via a generic
  `tools=` interface (the existing retrieval loop already exposes this via its
  tool-calling agent). Adapters become user-contributed.

**Pick B.** The Mem0 playbook was B for two years before they got acquired and
started chasing vendor cloud. We should not repeat their mistakes in the other
direction by pre-emptively coupling to four frameworks whose APIs change monthly.

"Pluggable" means the *library* can be imported, the *verbs* have a stable
contract, and the *retrieval loop* can be called from any tool-calling agent.
It does not mean we ship the adapter for every framework. That is
"framework-shaped" — the very anti-pattern SPEC.md §6 #5 says we want to avoid.

---

## 3. MCP is a distraction we can defer

Adding MCP to v0.1 is the single highest-cost, lowest-reward item in SPEC.md.

**Cost:**
- A stdio daemon (`mcp_server.py`) that needs to handle JSON-RPC framing,
  schema versioning, capability negotiation, error codes.
- A second launch path (`mragent serve --mcp`) that is not the same as the
  library — meaning any bug we fix in the library needs a parallel fix in the
  MCP layer.
- A `pyproject.toml` dep on `mcp` (or hand-rolled JSON-RPC), which is a real
  dep that has to keep working on Python 3.10+ for the next two years.
- A test surface that is hard to unit-test (stdio protocols) and easy to
  break silently (schema mismatches with Claude Code's MCP client).

**Reward:**
- "Drop-in for Claude Code / OpenCode / Hermes" — which **already work via the
  generic tool-calling agent interface**. Hermes has native tool-call
  support. Claude Code has MCP, but it also has any tool via its plugin SDK.
  OpenCode has OpenAPI-shaped tool registration. LangGraph has `BaseTool`.

Every one of those frameworks can call a Python function. Our retrieval loop
*is* a Python function. They don't need MCP. They need `from mragent_oss import
Memory`. **MCP is one of five tool-call protocols** in active use today (MCP,
OpenAI function-calling, LangChain tools, Hermes native, raw HTTP). We are not
going to ship adapters for all five. Why is this one special?

**Defer it.** A community member who wants MCP will write a 60-line wrapper in
a weekend using `mcp.server.fastmcp`. That's what `mragent-mcp` (separate
package, separate repo) is for, six months after v0.1 stabilizes.

---

## 4. Benchmarks are a research tax on production users

SPEC.md §4 puts `bench/` in the main package:
```
├── bench/
│   ├── locomo.py
│   ├── longmemeval.py
│   ├── judge.py
│   └── token_counter.py
```

And SPEC.md §7 makes "LoCoMo benchmark reproduces paper's headline" a release
criterion.

**Problems:**

1. **PyPI bloat.** `pip install mragent` should give users a memory layer, not
   a benchmark harness. The `bench/` directory pulls in `datasets`,
   `huggingface_hub`, the LoCoMo JSON files (~50MB compressed), and an
   LLM-as-judge client. None of that is needed at runtime.

2. **Test surface confusion.** A user who finds a bug in `bench/locomo.py`
   files an issue against `mragent`. Maintainers triage. Half the issue
   traffic becomes "your benchmark broke against the new LoCoMo release" —
   the A-MEM trajectory, *exactly*.

3. **Version coupling.** Benchmarks need a frozen reference LLM and frozen
   data. Production library needs to evolve fast. Coupling them in one repo
   means we either freeze the library to match the bench or we let the bench
   rot while the library ships. Both are bad.

4. **The "release criterion" framing is wrong.** SPEC.md §7 says "≥ paper's %
   — TBD with budget LLM." That's a research claim, not a release criterion.
   Release criteria for a library are: the public API doesn't break, tests
   pass, the CLI works, the SQLite file round-trips. Benchmark reproduction is
   a *paper artifact* and belongs in the paper's repo or a dedicated `mragent-bench`.

**Fix:** Create `github.com/<org>/mragent-bench` as a separate package. Pull
LoCoMo/LongMemEval data from HF there. Run it manually or in CI-nightly, not
in the v0.1 release gate. Users who care about reproduction `pip install
mragent-bench` separately.

---

## 5. Postgres storage in v0.1 is premature

SPEC.md §3 lists "Optional storage: Postgres, in-memory — Same `Storage`
protocol." That's the *correct* principle. The error is putting the Postgres
impl in `core/storage.py` of v0.1.

**Right way:** Ship `core/storage.py` with `Storage` (ABC), `SqliteStorage`,
`MemoryStorage` (in-process dict, for tests). Two implementations, both
production-grade, both in the same file or sibling files. Postgres users write
a 50-line shim that implements `Storage.put_cue`, `Storage.get_cues_by_tag`,
`Storage.find_events`, etc. **That 50-line shim is the spec.** We provide the
interface, not every backend.

Why is this not a regression? Because:
- The `Storage` ABC *is* the integration surface. Anyone writing a custom
  backend reads the ABC and writes to it. We do not need to maintain a Postgres
  impl to make the ABC valid.
- A shipped Postgres impl becomes a maintenance item: schema migration
  compatibility, psycopg/SQLAlchemy version drift, async-vs-sync API surface,
  pgvector extension assumptions.
- Anyone who actually wants Postgres in production has the 50-line shim done
  in an afternoon. **And they will do it better than we will** because they
  know their Postgres version, their pgvector install, their pool config.

This is the same pattern SQLAlchemy used: `Engine` ABC + `sqlite://` default +
"write your own dialect" as the documented extension point. Nobody complained.

---

## 6. The four adapters are 200 LOC we should not write

SPEC.md §4 proposes:
```
├── adapters/
│   ├── claude_code.py     # MCP server entry point
│   ├── opencode.py        # MCP server entry point (shared)
│   ├── hermes.py          # Hermes plugin entry point
│   └── langgraph.py       # BaseStore shim
```

Each is "~50 LOC" per SPEC.md §3. So 200 LOC total. That's not the problem —
200 LOC is small. The problem is:

- **Claude Code and OpenCode are MCP servers** — both wrappers around the same
  `mcp_server.py` we already shouldn't ship (see §3). Two adapters, zero new
  functionality, double the test surface.
- **Hermes** — every Hermes plugin is at the mercy of Hermes's plugin API
  churn. We don't control that surface. We don't even know if the Hermes plugin
  API will exist in six months.
- **LangGraph** — `BaseStore` shim is genuinely useful, but it's 30 LOC and
  belongs in `langgraph-mragent` (separate package, maintained by someone who
  uses both).

**The pattern that works:**
- `mragent` (this repo): library + CLI. No adapters.
- `mragent-mcp` (separate package, opt-in): MCP server wrapper. Maintained by
  whoever cares about MCP. v0.5 or later.
- `mragent-hermes` (separate package, opt-in): Hermes plugin. Maintained by
  whoever uses Hermes. Maybe never.
- `mragent-langgraph` (separate package, opt-in): LangGraph BaseStore shim.
  Maintained by whoever uses LangGraph.

This is exactly how FastAPI split out `fastapi-users`, `fastapi-cache`,
`fastapi-limiter` etc. into separate packages. The core stayed small and
adoption grew. Mem0 also did this — `mem0ai`, `mem0-client`, `mem0-server`
were three packages at one point before the vendor consolidation.

---

## 7. The exact minimal v0.1 surface

If we adopt this position, MRAgent-OSS v0.1 looks like this:

### 7.1 File tree

```
mragent/                              # 700 LOC total, target
├── pyproject.toml                    # deps: numpy, openai (or httpx), sqlite3 (stdlib)
├── README.md                         # self-host quickstart, no cloud pitch
├── LICENSE                           # MIT
├── src/mragent/
│   ├── __init__.py                   # exports: Memory
│   ├── _types.py                     # CueNode, EpisodicNode, SemanticNode, TopicNode
│   ├── graph.py                      # CTC graph — add_event, find_cues, edges_by_tag, link
│   ├── storage.py                    # Storage ABC + SqliteStorage + MemoryStorage (3 classes)
│   ├── embeddings.py                 # Embedding ABC + OpenAIEmbedding impl + DeterministicEmbedding (for tests)
│   ├── llm.py                        # OpenAI-compatible client (any provider), 2 prompt templates
│   ├── ingest.py                     # REWRITE + EMBED + EXTRACT_KEYWORD pipeline
│   ├── retrieve.py                   # the tool-calling loop, 7 tools, MAX_ROUNDS=8
│   ├── memory.py                     # the 6 verbs: retain, recall, reflect, tentative, prune, link
│   └── cli.py                        # 3 commands, period
└── tests/
    ├── test_graph.py
    ├── test_storage_sqlite.py
    ├── test_ingest.py
    ├── test_retrieve.py
    ├── test_memory_api.py
    └── test_cli.py
```

That is **10 Python files, ~700 LOC of source**. Tests are ~400 LOC. pyproject
declares `numpy` and `httpx` as runtime deps, `pytest` as dev dep. No MCP. No
LangGraph. No Claude Code. No LoCoMo. No Postgres. No benchmark harness.

### 7.2 Public API

```python
from mragent_oss import Memory

m = Memory.open("~/.mragent/store.db")   # SQLite default, zero config
m.retain(dialogue, role="user")           # runs REWRITE + EMBED + EXTRACT_KEYWORD
m.recall(question, scope="confirmed")    # runs the retrieval loop, returns answer + evidence
m.reflect(notes)                          # reflective consolidation
m.tentative(event_id)                     # mark reasoning-branch scratch
m.prune(event_id)                         # mark pruned (default recall excludes)
m.link(cue_id, event_id, tag)             # explicit (c, g, v) edge
```

That's it. One class. Six verbs (per SPEC.md §2.4). `Storage` and `Embedding`
are ABCs in the public namespace for anyone who wants to plug in Postgres,
pgvector, Cohere, local sentence-transformers, etc. — they write the impl, we
don't ship it.

### 7.3 CLI — three commands, period

```
mragent init    [path]                 # create the SQLite store
mragent ingest  <file.jsonl>           # populate the CTC graph
mragent query   <question>             # run the retrieval loop, print answer + evidence
```

That's it. No `mragent serve`. No `mragent bench`. No `--mcp` flag. Three
commands. The verb-to-command mapping is 1:1 with `Memory.retain` /
`Memory.recall` plus `init`. Anyone who wants a server writes
`mragent-mcp` (separate package).

### 7.4 What we removed vs SPEC.md

| SPEC.md item | Removed because | Replacement |
|---|---|---|
| `mcp_server.py` | MCP is one of five tool-call protocols | `mragent-mcp` (separate pkg, later) |
| `adapters/claude_code.py` | Coupled to Claude Code version | `mragent-mcp` covers it |
| `adapters/opencode.py` | Same as above | `mragent-mcp` |
| `adapters/hermes.py` | Hermes plugin API churn | `mragent-hermes` (separate pkg, opt-in) |
| `adapters/langgraph.py` | 30 LOC, niche | `mragent-langgraph` (separate pkg) |
| `bench/locomo.py` | Research artifact, 50MB data | `mragent-bench` (separate pkg/repo) |
| `bench/longmemeval.py` | Same | `mragent-bench` |
| `bench/judge.py` | LLM-as-judge is research | `mragent-bench` |
| `bench/token_counter.py` | Token accounting is benchmark-specific | `mragent-bench` |
| Postgres storage impl | 50-line shim users write themselves | `Storage` ABC is the contract |
| `mragent serve` (any flavor) | Operational weight (Letta) | Library + CLI only |

### 7.5 What we kept vs SPEC.md

Everything in SPEC.md §2 (the algorithm) — the CTC graph, the 3-stage ingest,
the retrieval loop with active reconstruction, the pruning verbs. The core
contribution. Untouched.

### 7.6 Release criteria (revised)

SPEC.md §7's release criteria include "MCP server runs in Claude Code, OpenCode,
Hermes (smoke-tested)" — that's now an out-of-scope v0.5 criterion for
`mragent-mcp`, not for this package. The v0.1 release criteria for **this
package** become:

- [ ] `pip install mragent` works with zero optional deps installed.
- [ ] `mragent init && mragent ingest sample.jsonl && mragent query "..."`
      reproduces the paper's headline behavior on a 5-dialogue smoke input.
- [ ] `Memory` class round-trips: retain N events, recall N events, no data
      loss across process restarts.
- [ ] 90%+ test coverage on `graph.py`, `storage.py`, `memory.py`, `retrieve.py`.
- [ ] README leads with self-host quickstart; no cloud-first language;
      no framework-adapter claims.
- [ ] LICENSE (MIT), one example in `examples/` directory (raw Python).

That's the bar. Six items. Shippable in a weekend.

---

## 8. Why this wins the adoption argument

The Mem0 arc — CLI + HTTP API + Python SDK, **no adapters, no benchmarks in the
core** — produced 60k stars in 18 months. Adapters came later (`mem0-claude`,
`mem0-vercel-ai`, `mem0-langchain`), as separate packages, mostly community-
contributed. **That's the playbook.**

The A-MEM arc — "research repo with a vague library interface and a benchmark
directory at the root" — produced <1k stars in two years, mostly from people
writing the paper.

The Letta arc — "Docker Compose, Postgres, React dashboard, OAuth, managed
cloud" — produced ~15k stars but a 5% fork-to-active-user ratio, because the
operational weight chokes the funnels.

The Hindsight arc — "Hermes plugin only" — capped at Hermes adoption.

**Minimalist core + ecosystem of opt-in packages is the only arc that has
worked.** Pick that arc. Ship the 700-LOC core. Let the ecosystem grow.

---

## 9. What I'm willing to concede

To be honest about this position, here are the things I would not die on the
hill for:

- **MCP later.** If after v0.1 ships, the first three GitHub issues are "give
  me MCP," then `mragent-mcp` becomes v0.2 and lives in this repo or a sibling
  one. Not before.
- **One Postgres impl eventually.** If a serious user shows up with a real
  Postgres requirement (not just "we use Postgres for everything else"), we
  write the impl. v0.3, not v0.1.
- **`examples/` directory.** Keep it tiny: one file showing `Memory` usage
  from raw Python. No framework adapters in `examples/`.

I am **not** willing to concede on:

- Shipping adapters for all four frameworks in v0.1.
- Shipping benchmarks in v0.1.
- Shipping MCP in v0.1.
- Shipping Postgres in v0.1.
- Anything in SPEC.md §4 that is not on the list in §7.1 of this document.

---

## 10. Direct responses to the strongest counter-arguments

The opposing position paper (`docs/argument_full_platform.md`) makes four
arguments that deserve direct answers, not hand-waving:

### 10.1 "claude-mem is at 74.8k stars because of MCP + IDE auto-detection"

This is the strongest card the other side can play. Counter-points:

- **claude-mem is not a Python memory layer.** It is an npm tool that wraps
  Claude Code's session lifecycle. Its "distribution story" is `npx
  claude-mem install` — a shell snippet that drops into `~/.claude/`. That
  install path is **only possible because claude-mem is itself a Claude Code
  extension**, not because it ships MCP. We are building a Python library
  that another agent imports. The install shape is different.
- **claude-mem's 269 releases came after it hit stars.** Read the timeline:
  the first MCP integration was release ~12. The first 60k stars came from the
  *idea* (memory persistence in Claude Code), not the artifact. The artifact
  followed attention, not the other way around. We can ship the Python core,
  earn attention, and add MCP in release v0.5.
- **claude-mem has zero adapters in any other framework.** It's a Claude-Code-
  only tool. That is *not* the "pluggable memory layer for any LLM agent
  framework" San wants. If we copy claude-mem's distribution shape, we
  betray the mission statement.
- **74.8k stars is the ceiling, not the floor, of that strategy.** A-MEM
  followed a similar pattern (paper → README → "to integrate, subclass X")
  and got 1.1k stars. The variance is huge. The *common factor* between the
  two is "the README claims something the repo doesn't deliver."

### 10.2 "Benchmarks in the repo are the trust signal — Mem0 got caught lying"

This is the second-strongest card. Two responses:

- **Zep caught Mem0 lying by running the *publicly available* LoCoMo
  benchmark with their own harness — not by reading Mem0's harness.** The
  lesson is not "ship your harness in the repo"; it is "make your benchmark
  numbers *reproducible* on a *publicly known* dataset." A pinned LoCoMo
  JSON file sitting in `mragent-bench/` (a separate repo) achieves the same
  reproducibility without polluting the library wheel.
- **A 200MB LoCoMo dataset in the PyPI wheel is a regression for the 95% of
  users who just want a memory library.** The trust signal we need for
  *adoption* is "pip install works, my agent gets better memory in 30
  seconds." The trust signal for *research credibility* is "the bench
  numbers reproduce." These are different audiences, different repos,
  different release cadences. Conflating them serves neither.

### 10.3 "A storage protocol with one implementation is a spec doc, not a feature"

This one I concede partly. **The fix is not Postgres. The fix is a second
implementation.** Specifically:

- Add `MemoryStorage` (in-process dict) as the second impl. It costs ~50 LOC.
- Both impls pass the same `test_storage.py` suite.
- The `Storage` ABC is now exercised by two implementations in CI.
- When (if) a real Postgres user shows up, the third impl is trivial.

This is **already in my §7.1 tree** — `storage.py` contains `Storage` ABC +
`SqliteStorage` + `MemoryStorage`. So this counter-argument does not change
my proposed surface. We get the "two impls, same interface" benefit without
shipping Postgres.

### 10.4 "Ship a thing people can use, not a spec doc people will not finish reading"

Agreed in spirit. The disagreement is about what "thing people can use" means.

- **Other side says:** "thing people can use" = MCP server + adapters so that
  end-users hit `claude mcp add mragent` and see new tools in Claude Code.
- **I say:** "thing people can use" = a Python import that any agent calls in
  3 lines of code, which works on every framework because every framework
  can call Python.

For Claude Code specifically: yes, the MCP path is one-liner. For OpenCode,
Hermes, LangGraph, raw Python, Jupyter notebooks, server-side batch jobs,
cron agents, evaluation harnesses, research scripts, and the next ten
frameworks that don't exist yet: **the Python import is the lower-friction
path**, not the higher-friction one.

The "thing people can use" is the **library**. The MCP server is the
"thing Claude Code users can use." Those are different things. Ship the
library first because it serves more users.

---

## 11. One sentence to summarize

**The fastest path to 10k stars and 100 real integrations is a 700-LOC library
with three CLI commands and a `Storage` ABC. Everything else is a tax on that
goal.**