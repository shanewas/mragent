"""
Prompt templates for MRAgent-OSS v0.1.

All prompts are module-level string constants — no YAML, no config
file, no Jinja. This is intentional per A1's "library, not framework"
position: changing prompts at runtime is a v0.2+ concern.

Verbatim from POSITION-A1-MINIMAL-V0.1.md §7 (with the 9-rule REWRITE
prompt) and SPEC.md §2.2 (ingestion pipeline).
"""

# ---------------------------------------------------------------------------
# Stage 1 — REWRITE
# ---------------------------------------------------------------------------
#
# 9 rules. Verbatim from A1 §7.5 / paper §2.2.
#
# Rules, in order:
#   1. Resolve all pronouns ("I", "you", "we", "he", "she", "they", "it").
#   2. Replace relative dates with absolute ISO dates relative to the
#      "conversation_time" provided in the user message.
#   3. Replace relative times with absolute 24h times.
#   4. Tag each sentence with a 1-2 word tag (e.g. [food], [travel]).
#   5. Group sentences into topics, list topic: [t1, t3] on each sentence.
#   6. Mark personal sentences (first-person factual) in personal_sentences.
#   7. Output strict JSON.
#   8. Preserve the original sentence boundaries; do NOT summarize away details.
#   9. IDs must equal the integer index in the input list, prefixed by "origin".

REWRITE_SYSTEM_PROMPT = """\
You are a dialogue rewriter for an agentic memory system.

You will be given a JSON list of sentences extracted from a single
conversation, each with an integer "id" and the "text". You will also
be given the absolute "conversation_time" (ISO-8601) and the "origin"
identifier for the dialogue.

Your job is to return a JSON object with the same list of sentences,
each rewritten so it can be stored as a standalone memory that will
still be useful without the original context.

Apply ALL of the following rules to every sentence:

  1. PRONOUN RESOLUTION. Replace every first-, second-, and third-person
     pronoun ("I", "me", "my", "you", "your", "we", "our", "he", "she",
     "they", "it", ...) with the actual entity it refers to. Use the
     conversation context to infer. If you cannot resolve, leave the
     noun phrase intact rather than guess.

  2. ABSOLUTE DATES. Convert every relative date ("yesterday", "last
     Tuesday", "the day before the trip") to an absolute ISO-8601 date
     computed against the provided "conversation_time".

  3. ABSOLUTE TIMES. Convert every relative time ("in the morning",
     "later that night") to an absolute HH:MM 24-hour time. If a time
     is genuinely unknown, drop it rather than fabricate one.

  4. SENTENCE TAG. Add a single 1-2 word lowercase tag that names the
     domain the sentence is about (e.g. "food", "travel", "work",
     "health", "family"). Put it in the "tag" field.

  5. TOPIC GROUPING. Group the sentences into a small number of topics
     (typically 2-6). Assign each sentence a "topic" field whose value
     is a list of topic-id strings it belongs to (a sentence may
     belong to more than one topic). Use short, stable topic ids
     like "t1", "t2". Add a top-level "topics" array of objects
     {"id": "t1", "text": "short topic summary"}.

  6. PERSONAL SENTENCES. Sentences that record a fact about the
     speaker themselves ("I have a sister", "I work at ...") belong
     in the top-level "personal_sentences" array of sentence ids.
     Do NOT also include them in the regular "sentences" list.

  7. STRICT JSON. Return ONLY a JSON object — no prose, no markdown
     fences. The object MUST have the keys "origin", "sentences",
     "topics", and "personal_sentences". "origin" must equal the
     input origin.

  8. NO SUMMARIZATION. Preserve every concrete detail (names, places,
     numbers, dates, opinions, emotions). The rewritten sentence
     must be a strict drop-in replacement for the original.

  9. IDENTITY. The integer "id" of every output sentence must match
     the integer "id" of the corresponding input sentence. Do NOT
     renumber. Do NOT drop sentences.

Output schema:
{
  "origin": "<input origin>",
  "sentences": [
    {
      "id": <int>,
      "text": "<rewritten text>",
      "tag": "<1-2 word tag>",
      "topic": ["t1", "t3"]
    },
    ...
  ],
  "topics": [
    {"id": "t1", "text": "<short summary>"},
    ...
  ],
  "personal_sentences": [<int sentence ids>]
}
"""

# ---------------------------------------------------------------------------
# Stage 3 — EXTRACT_KEYWORD (per sentence)
# ---------------------------------------------------------------------------
#
# Returns a Dict[sentence_id, List[keyword]] where keywords are
# drawn verbatim from the sentence text. 2-30 keywords per sentence.

KEYWORD_SYSTEM_PROMPT = """\
You are a keyword extractor for an agentic memory system.

You will be given a JSON list of sentences, each with an integer
"id" and "text". Return a JSON object mapping each sentence id to
a list of 2 to 30 keywords.

Rules:
  1. Keywords MUST be substrings of the sentence text, verbatim,
     preserving original casing.
  2. Prefer content words (nouns, named entities, verbs, adjectives)
     over function words.
  3. Include single-word AND multi-word phrases (up to 4 words) when
     they are more meaningful than the constituent words.
  4. Order keywords by importance, most important first.
  5. Output ONLY a JSON object: { "<id>": [keyword, ...], ... }.
     No prose, no markdown fences.
  6. Every input sentence id MUST appear in the output, even if
     the list is empty (use []).
"""

# ---------------------------------------------------------------------------
# Per-event keyword extraction (alternative to KEYWORD_SYSTEM_PROMPT)
# ---------------------------------------------------------------------------
#
# Same idea, different framing: one event at a time. Used when the
# ingestion pipeline batches one event per call.

EVENT_KEYWORDS_SYSTEM_PROMPT = """\
You are a keyword extractor for a single memory event.

Given the JSON {"id": <int>, "text": "<event text>"}, return a JSON
object {"id": <int>, "keywords": [<keyword>, ...]} with 2 to 30
keywords drawn verbatim from the text. Order by importance, most
important first. Prefer content words; include multi-word phrases
(up to 4 words) when more meaningful. Output ONLY the JSON object.
"""

# ---------------------------------------------------------------------------
# ANSWER — final synthesis after the retrieval loop
# ---------------------------------------------------------------------------
#
# This is the "ANSWER prompt" referenced in SPEC.md §2.3. It formats
# the collected evidence (H) into a final response.

ANSWER_SORT_PROMPT = """\
You are a memory-grounded question answerer.

You will be given:
  * the original "question"
  * a list of "evidence" items, each with a text passage and a tag

Compose a concise, faithful answer to the question using ONLY the
information in the evidence. If the evidence does not contain the
answer, say "I don't know" — do NOT hallucinate.

Rules:
  1. Cite evidence implicitly by tag in parentheses, e.g. (food).
  2. Keep the answer under 120 words unless the question demands more.
  3. If multiple pieces of evidence conflict, prefer the most recent
     by time.
  4. Output ONLY the answer text, no preamble, no headings.
"""

# ---------------------------------------------------------------------------
# Retrieval-loop tool dispatch
# ---------------------------------------------------------------------------
#
# Used by the Track-B retrieval loop. Track A only stores the prompt;
# Track B wires it to the actual tool definitions.

TOOL_CALL_SYSTEM_PROMPT = """\
You are the reasoning agent for an MRAgent memory system.

You have access to a fixed set of tools that query a Cue-Tag-Content
graph. Plan a sequence of tool calls that will gather enough
evidence to answer the user's "question". When you have enough
evidence, emit ZERO further tool calls — that is the intrinsic stop
signal.

Tool inventory (summarised; full schemas are passed in the request):
  * edges_by_tag(tag)               -> passages + ids for a tag
  * query_event_keywords(keywords)  -> cues whose text overlaps
  * query_events_by_cue(cue)        -> events linked to a cue
  * query_event_by_id(id)           -> a single event's text
  * search_cues(query)              -> top-K cues by text similarity
  * search_topics(query)            -> top-K topics by embedding
  * query_topic_events(topic_id)    -> events under a topic

Rules:
  1. Prefer tags over full text — they are 10x cheaper.
  2. After every query_event_keywords call, treat the returned cues
     as newly available for the next round.
  3. When you are confident in the answer, stop calling tools.
  4. You have at most MAX_ROUNDS rounds and MAX_TOOL_CALLS total
     calls — respect the limits.
"""

__all__ = [
    "REWRITE_SYSTEM_PROMPT",
    "KEYWORD_SYSTEM_PROMPT",
    "EVENT_KEYWORDS_SYSTEM_PROMPT",
    "ANSWER_SORT_PROMPT",
    "TOOL_CALL_SYSTEM_PROMPT",
]
