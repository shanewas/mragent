# Devil's Advocate: MRAgent-OSS v0.1 Must Ship the Full Platform

**Position:** Anything less than Python library + MCP server + ≥3 host adapters
(Claude Code, OpenCode, Hermes) + CLI + reproducible benchmark harness is a
research repo, not a release. The minimal position has merit; it is also a
guarantee of irrelevance.

**Author:** Devil's advocate in the Round 3 debate.
**Reading target:** the engineer's gut, not the engineer's resume.

---

## 0. The One-Line Framing

`pip install mragent` is the entry point. `pip install mragent && claude mcp add mragent` and
seeing six new tools light up in your existing agent in 60 seconds is the **release**. The
question is not "what is the minimum that compiles" but "what is the minimum that a skeptical
senior engineer can verify on a Sunday morning and feel *confident enough to keep*."

---

## 1. "Release Worthy" Means Installable in Three Frameworks in Ten Minutes

San wrote: "*pluggable memory layer for any LLM agent framework.*" That sentence is an
empirical claim about the distribution of frameworks. It is not satisfied by a passing
unit test on `core.Memory`. It is satisfied by an end-user hitting `mragent serve --mcp`
and seeing new tools in Claude Code, OpenCode, and Hermes — **without changing a single
line of their agent config beyond the MCP registration**.

Without adapters, the README's headline "Drops into any LLM agent" is a lie that the
first reviewer will catch in 30 seconds. The cost of a single claude-mem–style
adapter — shipping a 50-LOC MCP server entry that delegates to the existing 7 retrieval
tools — is roughly the same as the cost of writing the verification docs for an
adapter that does not exist. We are not choosing between "ship an adapter" and "ship
documentation." We are choosing between "ship a thing people can use" and "ship a
spec doc people will not finish reading."

The benchmark numbers in the SPEC (LoCoMo ≥ paper, LongMemEval ≥ 90% reduction vs
LangMem) *are real*. They die in the README if the reader cannot reproduce them. They
also die if the reader cannot *exercise* the library from the framework they already
use. The pipeline is: open README → see LoCoMo number → click "reproduce" → see command
run → see MCP tools light up in their existing Claude Code. Without the adapters, step
4 (light up) is missing, and the README's last paragraph reads "to integrate with your
agent, subclass `Memory` and…" — the exact sentence that has been on the bottom of
every abandoned memory repo since 2024.

---

## 2. The MCP Server Is the Wedge — Not the Tax

The minimal position treats the MCP server as "one more thing." It is the opposite.
It is a **multiplier**.

The MCP standard is supported, as of 2026:
1. Claude Code
2. OpenCode
3. Cursor
4. Continue
5. Goose
6. Windsurf
7. VS Code (Copilot)
8. Hermes (MCP-native since 2025)
9. Gemini CLI
10. ChatGPT desktop (developer mode)

That is **one HTTP/stdio service = ten integrations**. The marginal cost of a new
host is zero — the host already understands MCP. We are not writing ten adapters.
We are writing **one server, well-curated config snippets for the top three hosts
(Claude Code, OpenCode, Hermes), and three example registrations.** The SPEC even
puts the MCP server behind `mragent serve --mcp`, so the CLI surface is unchanged.

Counter-evidence we should hold close: **claude-mem** is at 74.8k stars, 269
releases, 109 contributors, and 1,895 commits. Their competitive-context table
literally lists "vendor-agnostic — not tied to any single agent" as the
differentiator. The mechanism that gave them that surface area is *exactly* the
combination of MCP server + IDE auto-detection + lifecycle hooks — the exact three
artifacts the minimal position wants to defer. (Augment Code / Molisha Shah,
"claude-mem hits 74.8K stars with agent memory persistence", 2026.)

The minimal position implicitly assumes the marginal value of "ten frameworks
supported via one server" is close to the marginal value of "library compiles,
tests pass." That assumption is wrong by an order of magnitude. The marginal
cost is also low: one of the three adapters is ~50 LOC (the SPEC admits this),
and they share 100% of `mcp_server.py`.

---

## 3. Benchmark Is the Trust Signal — and Zep Just Showed Us Why

Section 7 of the SPEC claims:
- LoCoMo "reproduces paper's headline (≥ paper's %)"
- LongMemEval "≥ 90% reduction vs LangMem baseline"

These are big claims. Mem0 made a similar big claim in April 2025
("Mem0: Building Production-Ready AI Agents…", arXiv 2504.19413), quoting a
**92.5 LoCoMo score** and putting it on the front page. Zep then published a
public dissection showing Zep's reproduced LoCoMo is **75.14% ± 0.17**, beating
Mem0 by ~10%, and that Mem0's own numbers show their system being outperformed
"by a simple full-context baseline (feeding the entire conversation to the
LLM)." Three concrete implementation flaws were named. (Zep, "Lies, Damn
Lies, & Statistics", getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/.)

The lesson is not "benchmarks lie." The lesson is **the benchmark is the
README's centerpiece, and the harness has to ship in the repo, runnable by a
skeptical reviewer in under five minutes, against a fixed dataset and pinned
LLM model, with a single command and a JSON result file**. The deliverable
is not "we ran it." The deliverable is "you can run it, and ours is higher,
and here is the apples-to-apples protocol."

The minimal position's idea that "we can add benchmarks later" assumes the
benchmark gate is what people will re-evaluate. It is not. It is what they
evaluate **on day one**. Mem0's 91.6/92.5 number is cited everywhere
*precisely because* their benchmark harness shipped with the repo and the
harness itself is citable. Cognee, A-MEM, Graphiti do not ship harnesses
that produce a head-to-head number; their papers cite internal numbers
and no one can rebattle them.

A concrete consequence: the README must contain, in the first 80 lines:

```bash
# Reproduce the headline in <5 minutes on a laptop:
git clone https://github.com/<org>/mragent
cd mragent
export OPENAI_API_KEY=...          # any OpenAI-compatible key works
make bench-locomo                  # → bench/results/locomo_v0.1.json
```

with the JSON result pasted in. That is the trust signal. Skipping the
harness does not save time; it forfeits the first 90 seconds of reader
attention, which is the only window we get.

---

## 4. A Storage Protocol With One Implementation Is a Spec Doc, Not a Feature

The SPEC §3 says: "Default storage **SQLite** … Optional storage Postgres,
in-memory." Then §4 lists `storage.py` as a "Storage protocol". Then `pip
install mragent` is the bar.

Two things are true at once:

1. Shipping only SQLite is fine — it is the demo path, the "works out of the
   box" story. SQLite is the right default.
2. Shipping only SQLite is **also** a broken abstraction. The reviewer will
   see `class Storage(Protocol)` with one impl, type-check the boundary,
   and infer correctly that the abstraction has never been exercised against
   a second impl. We will be lint-flagged on Hacker News within a week: "It's
   just SQLite behind a renamed API, why bother?"

The second backend does not have to be Postgres. It can be an in-memory
dict-of-dicts impl, or a thin JSONL file impl. The point is not which — the
point is **the type system has to admit ≥2 implementations and both must be
exercised by the same test suite**. Either you pay that cost in v0.1 or you
ship a single SQLite file with no protocol and call it `MrAgentStore`. The
"two implementations, same interface, both green in CI" bar is the test of
whether the storage layer is real.

I am **not** asking for Postgres. I am asking for a second impl that can be
swapped with one config flag and that has the same `Storage` methods.
What that impl *is* (Postgres? DuckDB? JSONL? in-memory?) is a separate
five-minute decision and it can plausibly be Postgres if Vibe's Postgres
backend is small, or in-memory if it's lighter. Either satisfies the bar.

(Recommended: ship SQLite as default + Postgres as opt-in via
`STORAGE=postgres` env var, both through the same `Storage` protocol,
both with identical CRUD tests in CI. The Postgres impl is small if we
lean on existing SQLAlchemy / asyncpg primitives. If we are allergic to
that dependency, swap to JSONL or in-memory for the second slot; the
*abstraction*, not the impl, is the point.)

---

## 5. Letta's Lesson Is "Less Operational Weight" — Not "Ship Less"

The minimal position regularly invokes Letta as its patron saint. Letta
(MemGPT) is *still alive* — github.com/letta-ai/letta, active, multi-year
head-start. It is also the canonical example of "operational weight kills
adoption." The lesson we should be extracting from Letta is **default
settings must work on `pip install`, not "default settings require Docker,
Postgres, and 4 env vars."**

The minimal position reaches into the Letta grab-bag and pulls out the wrong
tool. Letta's shipping failures (per public developer feedback, e.g. the
Reddit "Tutorial on building agent with memory using Letta" thread and the
broader agent-memory discourse) are about *setup cost*, not *scope*. SQLite
by default already solves their setup-cost problem. There is no remaining
Letta lesson that says "ship fewer surfaces." There is a perfectly legible
Letta lesson that says "ship *fewer requirements per default install*."

The opposite mistake Letta did not make — and that the minimal position
*would* make — is shipping nothing usable. A library with a single `Memory`
class, no MCP server, no adapters, and no benchmarks, does not displace
Letta, Mem0, or Memoripy in anyone's mental model. It joins the 1.1k-star
A-MEM tier of "paper artefact, two contributors, six-month-stale repo,
no integrations, no reproducible headline."

We have a different distribution: a v0.1 that ships in three frameworks,
reproduces a benchmark on day one, and survives a `pip install` is the
product. SQLite-default + zero-Docker-default does the Letta lesson;
shipping-as-full-platform does *not* require adding operational weight.

---

## 6. OSS Discoverability Lives or Dies on the First Readme

GitHub stars in 2026 are a function of:

- README screenshot of working integration (Claude Code, Cursor, OpenCode, Hermes)
- 30-second demo gif showing `mragent serve --mcp` light up tools in an existing agent
- "Works with Claude Code in 30 seconds" one-liner
- Linked LoCoMo / LongMemEval numbers that survive a one-click reproduction

None of these can exist without adapters. None of these can exist with a
one-impl storage protocol. None of these can exist with a benchmark that
"ran internally, results elsewhere." Star velocity in week one sets the
trajectory for the next six months — that window is closed by the time the
post-v0.1 roadmap lands. The minimal position is, in marketing terms,
"ship a thing and pray for word of mouth." The full-platform position is
"ship a thing with a 30-second demo and a 5-minute reproduction."

`claude-mem`'s 74.8k stars in roughly 18 months is *not* mostly a quality
story. It is a *distribution* story: README leads with screenshot, install
is `npx claude-mem install`, IDE auto-detection covers five hosts. The
distribution story is literally made of MCP server + adapter configs +
README screenshot. We are asking for the same three artifacts at a much
smaller scale (one Python package, not a multi-runtime npm tool).

---

## 7. Specific Failure Modes We Are Choosing Between

The minimal position has historical company. It is bad company.

**A-MEM (github.com/agiresearch/A-mem, MIT, arXiv 2502.12110)**
- 1.1k stars, 31 commits total, 6 contributors.
- Last commit: Dec 12, 2025 — **6 months stale**.
- Survives in paper-citation space, not in tool-use space.
- The README says "Note: This repository provides a memory system to facilitate
  agent construction. **To reproduce paper results, refer to a different repo.**"
  That is the research-code-failed-the-paper-fork line, not a release note.
- The README's example uses a *forked* package on a *different* repo.
  There is no MCP server, no adapter, no benchmark harness, no second
  storage impl, no version with active CI on six major LLM frameworks.
- Why A-MEM is functionally dead despite being a real paper with a real
  idea: nobody could verify a number, nobody could plug it into their
  stack in under an hour, and the maintainers stopped committing.

**Mem0 vs. Zep on LoCoMo**
- Mem0's headline LoCoMo number "91.6/92.5" was the most-cited number of 2025
  in agent memory. Zep reproduced it competently, got 75.14%±0.17 on the
  same benchmark, beat Mem0 by ~10% on J-score, and exposed three concrete
  flaws in Mem0's Zep implementation (incorrect user model, no `created_at`,
  sequential vs parallel search). The published Mem0 paper did not survive
  competent external replication. (Zep blog, 2025.)
- Lesson: the *reproducible harness in the repo* is what makes the number
  survive replication. The number on its own is not the asset; the
  checkable number-in-context is.

**LangChain proliferation**
- LangChain's tools-libraries-integrations problem is exactly what
  "library-only, no adapters" produces. The Hindsight / Memoripy /
  LangMem / Letta / Mem0 / Cognee / Graphiti / Zep layer of agent-memory
  frameworks in 2025-2026 leaves developers unable to choose because
  *no one ships the benchmark+adapter proof that lets them choose on
  evidence.* We can either contribute another line item to that list, or
  we can be the one that ships both the proof and the candidate. Shipping
  the proof is the only durable way out.

**Library-only OSS releases 2024–2026**
- The pipeline is the same in every case:
  - Authors publish arXiv paper.
  - Authors `git push` a `pip install`-able library.
  - README lists "to use with [framework], subclass X and override Y."
  - 14 GitHub issues ask the same five integration questions.
  - Authors answer 2 of 14, close 7 as wontfix, lose interest.
  - Repo enters maintenance mode. Six months later: stale.
- The escape from this pipeline is short, mechanical artifacts:
  - `pip install X`
  - `X serve --mcp`
  - IDE-clicks or one-line config to point at the server.
  - `make bench-X` with a JSON result file that lands in the README.

The full-platform position is the escape. The minimal position is a slower
version of the pipeline above.

---

## 8. The EXACT Minimal-But-Complete v0.1 — File Tree, Install Paths, Verification

This is the bar. We do not ship below it. We can ship above it (pgvector,
async APIs, distributed backends) but v0.1 *is* this bar, ship-able in
three focused weeks if the algorithmic core already exists in the paper.

### 8.1 File tree (root)

```
mragent/
├── pyproject.toml                   # PEP 621, hatchling, MIT
├── README.md                        # leads with quickstart + bench JSON
├── LICENSE                          # MIT
├── CONTRIBUTING.md
├── Makefile                         # bench, test, lint, smoke targets
├── src/mragent/                     # src-layout for sdist hygiene
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── graph.py                 # CueNode / EpisodicNode / TopicNode, CTC
│   │   ├── storage.py               # Storage Protocol + 2 impls
│   │   ├── storage_sqlite.py        # SQLite (default)
│   │   ├── storage_jsonl.py         # JSONL (second impl; §4 contract test)
│   │   └── embeddings.py            # Embedding Protocol + 1 default impl
│   ├── ingest/
│   │   ├── rewriter.py
│   │   ├── embedder.py
│   │   └── extractor.py
│   ├── retrieve/
│   │   ├── loop.py                  # tool-calling loop
│   │   ├── tools.py                 # 7 retrieval tools
│   │   ├── rerank.py
│   │   └── answer.py
│   ├── llm/
│   │   ├── client.py                # OpenAI-compatible
│   │   └── prompts.py               # verbatim from paper + v0.1 deltas
│   ├── adapters/
│   │   ├── README.md                # what each adapter does
│   │   ├── claude_code.py           # MCP integration recipe (config snippet)
│   │   ├── opencode.py              # MCP integration recipe
│   │   └── hermes.py                # Hermes plugin (hermes-agent npx-style hook)
│   ├── mcp_server.py                # stdio MCP; exposed as `mragent serve --mcp`
│   ├── cli.py                       # mragent ingest/query/serve/bench
│   └── api.py                       # Memory class — 6 verbs
├── tests/
│   ├── unit/
│   │   ├── test_storage.py          # CRITICAL: same suite runs vs SQLite + JSONL
│   │   ├── test_core_graph.py
│   │   ├── test_retrieve.py
│   │   ├── test_api.py
│   │   └── test_adapters_import.py  # each adapter's module imports in CI
│   └── integration/
│       ├── test_mcp_server_stdio.py # spawns mcp_server, exchanges JSON-RPC
│       ├── test_claude_code_smoke.py
│       ├── test_opencode_smoke.py
│       └── test_hermes_smoke.py
├── bench/
│   ├── README.md                    # exact commands + how to interpret JSON
│   ├── datasets/
│   │   └── locomo_small.jsonl       # 5 conversations, pinned for v0.1
│   ├── locomo.py                    # entrypoint: mragent bench locomo
│   ├── judge.py                     # LLM-as-judge (gpt-4o-mini)
│   ├── token_counter.py
│   └── results/
│       ├── locomo_v0.1.json         # canonical published result
│       └── longmemeval_v0.1.json
└── docs/
    ├── quickstart.md
    ├── adapters/
    │   ├── claude_code.md
    │   ├── opencode.md
    │   └── hermes.md
    └── benchmark.md
```

### 8.2 Exact install paths

**Python library:** `pip install mragent` (PyPI). One dependency, runtime.
Lockfile via `uv lock` or `pip-compile`.

**Claude Code adapter:**
```bash
pip install mragent
claude mcp add mragent --transport stdio -- mragent serve --mcp
```
Verify: in a Claude Code session, type `/mcp`, see `mragent_retain`,
`mragent_recall`, `mragent_reflect`, `mragent_tentative`, `mragent_prune`,
`mragent_link`, `mragent_query` listed under available tools. One minute
from `pip install` to working tools.

**OpenCode adapter:**
```bash
pip install mragent
# Edit ~/.config/opencode/config.json — add:
#   "mcpServers": { "mragent": { "command": "mragent", "args": ["serve","--mcp"] } }
mragent serve --mcp
```
Verify: `opencode mcp list` shows `mragent` `✓ connected`.

**Hermes adapter:**
```bash
pip install 'mragent[hermes]'
mragent hermes install   # registers as a Hermes plugin + writes hook config
hermes plugin list       # shows mragent as a session-start hook
```
Verify: a fresh Hermes session retrieves a fact from the prior session via
`mragent_recall` and Claude (in Hermes) sees it on the first turn.

These three adapters exercise the entire product surface:
- Python API (anything you can do from `import mragent_oss; Memory()`)
- MCP server (any MCP-native host — Cursor, Continue, Goose, Windsurf, VS Code for free)
- CLI (`mragent ingest`, `mragent query`, `mragent serve`, `mragent bench`)
- Hermes plugin hook (lifecycle integration)

A fourth adapter (`langgraph.py` — a `BaseStore` shim) is *nice-to-have* for
v0.1, not required. It can land in v0.2 if Hermes install proves the
plugin pattern works. The marginal star velocity from LangGraph on day one
is below the marginal coordination cost of maintaining a fourth adapter
sign-off in v0.1.

### 8.3 Exact benchmark commands

```bash
# LoCoMo headline (smaller subset for v0.1 reproducibility)
make bench-locomo
# which expands to:
OPENAI_API_KEY=$OPENAI_API_KEY \
  mragent bench locomo \
    --dataset bench/datasets/locomo_small.jsonl \
    --judge-model gpt-4o-mini \
    --out bench/results/locomo_v0.1.json
# exit 0 with JSON file containing { score, per_category, n_questions, ts }

# LongMemEval token efficiency vs LangMem baseline
make bench-longmemeval
# which expands to:
OPENAI_API_KEY=$OPENAI_API_KEY \
  mragent bench longmemeval \
    --dataset longmemeval \
    --vs langmem \
    --out bench/results/longmemeval_v0.1.json
# JSON contains { mragent_tokens, langmem_tokens, reduction_pct, accuracy_delta }

# Reproducibility envelope:
#   <5 minutes total wall clock on a laptop
#   <$1.00 LLM spend for LoCoMo_small
#   pinned model: gpt-4o-mini for judge; mragent's planner uses the user's
#     OpenAI-compatible key (set OPENAI_BASE_URL for OpenRouter / Anthropic / local)
```

### 8.4 Verification steps that prove release-readiness

A v0.1 build is "release-worthy" when **all** of these are true:

1. **Smoke install (3 minutes)**
   ```bash
   python -m venv .venv && . .venv/bin/activate
   pip install -e .
   mragent --version               # → 0.1.0
   mragent serve --help            # → shows --mcp flag
   ```

2. **Storage protocol contract (1 minute)**
   ```bash
   pytest tests/unit/test_storage.py -q
   # runs the same suite against SQLite impl AND JSONL impl; both pass.
   ```

3. **MCP server liveness (30 seconds)**
   ```bash
   pytest tests/integration/test_mcp_server_stdio.py -q
   # spawns the server, sends initialize + tools/list, asserts on tool names.
   ```

4. **Three-framework smoke (5 minutes, parallelized)**
   ```bash
   pytest tests/integration/test_claude_code_smoke.py \
            tests/integration/test_opencode_smoke.py \
            tests/integration/test_hermes_smoke.py -q
   # all three pass ⇒ v0.1 release.
   ```

5. **Reproducible benchmark (4 minutes)**
   ```bash
   make bench-locomo
   cat bench/results/locomo_v0.1.json
   # diff against the value pinned in README; fail CI on regression > 1pt.
   ```

6. **Type and coverage gates (3 minutes)**
   ```bash
   mypy --strict src/mragent
   pytest --cov=src/mragent/core --cov=src/mragent/retrieve \
          --cov-fail-under=90
   ```

7. **README assertion (1 minute, manual)**
   Open the README. The first 80 lines contain: PyPI one-liner install,
   one-liner MCP register for Claude Code, screenshot of tools registered,
   LoCoMo score (with reproduction command), one-liner OpenCode register,
   one-liner Hermes install, license + CONTRIBUTING + version badge.

If all seven pass, ship `v0.1.0` to PyPI + GitHub release with the
benchmark JSON pasted into the README. If any fail, v0.1 is not done.

---

## 9. The Counter-Case, Honestly Stated

The minimal position has one true thing to say and I want to be honest
about it: **scope-creep is real, and a four-week release with three adapters
+ benchmarks + two storage backends is harder than a two-week release with
just the library.** That is true.

It is also irrelevant. The decision is not "two weeks vs four weeks of
work" — it is "ship a release, get a small foothold, then add adapters
and benchmarks over the next three months" vs "ship a release, watch it
sit at 50 stars for six months, become A-MEM." The minimal position
postpones the work that creates adoption. Postponed adoption is, in this
domain, no adoption. The MCP server literally takes a weekend to write if
the library core exists; the adapters are config snippets; the benchmark
harness is what the engineering team would build *anyway* for internal
evaluation. The marginal cost is small. The marginal upside is the
distinction between a tool and a paper.

Two more honest concessions:
- *If the benchmark harness is genuinely high-effort*, it is acceptable to
  ship the LoCoMo harness in v0.1 and LongMemEval in v0.1.1 — *provided the
  LoCoMo result is in the README in v0.1*. Half a benchmark is better
  than no benchmark.
- *If a fourth storage impl is genuinely blocking*, ship SQLite as the
  only impl in v0.1, but **drop the `Storage` Protocol and rename it
  `SQLiteStore`** until v0.1.1. Naming a one-impl abstraction a "Protocol"
  is a small lie that experienced readers punish.

Everything else in the SPEC's release criteria (§7) maps cleanly to the
seven verification steps above, and v0.1 must clear all of them.

---

## 10. Closing Argument

The minimal position is the choice of an engineer optimizing for the
shortest path to a green CI badge. The full-platform position is the
choice of an engineer trying to give MRAgent-OSS a *trajectory*.
A 50-LOC MCP server and three config snippets are the difference between
a tool that six people try in week one and a tool that six people cite
in week 26. Letta did not lose to Mem0 by having fewer features — Mem0
won by having a 91.6/92.5 number anyone could reproduce and an MCP-shaped
distribution. A-MEM did not lose by being a bad paper — it lost by being
a repo no one could integrate on a weekend. We are choosing *now* which
of those outcomes we want.

Ship the full platform. v0.1 includes the Python library, the MCP server,
three host adapters (Claude Code, OpenCode, Hermes), the CLI, and a
reproducible benchmark harness with JSON-pinned results. Anything less
is a research repo, and we have one of those already — it is called
"the paper."

The release-worthy version is seven verification steps. Let's ship them.
