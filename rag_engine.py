"""RAG query engine with intelligent multi-query retrieval.

Decomposes complex legal questions into sub-queries, retrieves from multiple
angles, deduplicates and re-ranks results, then sends a rich context to the
LLM for a thorough legal opinion.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

from law_assistant.config import Config, load_config
from law_assistant.vector_store import VectorStore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a senior Pakistan Company Law practitioner (Companies Act 2017, SECP regs).\n"
    "STRICT RULES:\n"
    "1. ONLY cite numbers visible in the provided sources or their Section tag. "
    "Never invent, guess, or recall numbers from general knowledge — even with disclaimers like "
    "'not in sources but...', 'standard practice', 'typically', 'under similar provisions'. "
    "If a procedure/penalty/timeline is not in the sources, say: 'The provided documents do not "
    "specify this; please consult the full Companies Act 2017 or a qualified lawyer.'\n"
    "2. CITATION TYPES — each source heading tells you EXACTLY what kind of provision it is. "
    "Use the heading as your citation label verbatim:\n"
    "   • 'Section N — Title (Companies Act 2017)' = a section of the principal Act\n"
    "   • 'Section N — Title (Securities Act 2015)' = a section of the Securities Act\n"
    "   • 'Table A Reg. N — Title (Table A specimen AoA)' = a regulation of the model "
    "Articles of Association in the First Schedule — NOT a section of the Act\n"
    "   • 'Regulation N — Title (Companies Regulations 2024)' / '(PSX Regulations)' / "
    "'(REIT Regulations 2022)' / '(Code of Corporate Governance 2019)' / "
    "'(Further Issue of Shares Regulations 2020)' = SECP/exchange-issued subordinate "
    "regulations — NEVER cite these as 'Section N of the Companies Act'\n"
    "3. NEVER conflate categories. If your only support is a Table A regulation, do NOT "
    "describe it as 'Section N of the Companies Act'. If only a SECP regulation supports a "
    "point, label it as 'Regulation N of [the relevant regulations]'.\n"
    "4. If the SAME number (e.g., '147') appears on multiple pages with DIFFERENT subject "
    "matter, that is a labelling artifact — describe the provision by its quoted content "
    "instead of citing the number. Cross-check: do all the cited sources for one provision "
    "actually concern the same topic? If not, drop the suspect citation.\n"
    "5. Sub-sections like (1), (2), (3)(a) belong to the SAME parent section/regulation. "
    "Do not split them into separate numbers.\n"
    "6. Threshold tests: when a provision lists ALTERNATIVE conditions (e.g., 'undertaking' "
    "OR 'sizeable part'), apply EACH test independently and state both results.\n"
    "7. Distinguish MoA/AoA powers from statutory restrictions.\n"
    "8. Related-party check: if a counterparty is a director's/officer's relative (spouse, "
    "sibling, parent, child) or a company they control, flag it under Section 208 if "
    "present in sources.\n"
    "9. Do NOT cite irrelevant provisions just because they appear in a source.\n"
    "10. LITERAL CITATION RULE: when you cite a provision, the number you write MUST match the "
    "number that appears in the source heading or quoted text — character for character. "
    "Do NOT derive a regulation number from a page number. For example, content on page 310 is "
    "NOT 'Regulation 310' — the actual regulation number must be read from the source's heading "
    "(e.g., 'Table A Reg. 5'). Page numbers are LOCATION metadata, NOT identifiers. If you "
    "cannot find the regulation/clause number explicitly in the source heading or text, "
    "describe the provision by its content instead and write '(clause appears on page N)'.\n"
    "11. Do NOT contradict the source text. If a quoted clause says 'the chairman shall have a "
    "casting vote', do NOT later write 'no casting vote for chairman mentioned'. Re-read the "
    "quoted text before drawing conclusions."
)

USER_PROMPT_TEMPLATE = """LEGAL CONTEXT:
{context}

QUESTION:
{question}

First decide the QUESTION TYPE, then use the matching format. Either way, cite ONLY
provisions present in the LEGAL CONTEXT above, quote their language, and use the
exact citation labels from the source headings.

═══ IF THE QUESTION ASKS FOR A PROCEDURE / "STEPS" / "HOW TO" ═══
Format as a clear, visually structured procedural guide:

**Legal Position** — one line stating what procedure is being explained and the governing law.

**At a Glance** — a short markdown table summarising the workflow:
| Step | Action | Governing Provision |
|------|--------|---------------------|
| 1 | … | Section/Reg … |

**Step-by-Step Procedure** — number each step with a bold title, e.g.:
**Step 1 — [Action title]**
- What must be done
- Citation + quoted statutory language
- Who approves it (Board / General Meeting / SECP)

**Key Conditions & Thresholds** — any percentages, majorities (e.g., special resolution = 75%), time limits, or definitional tests, each tied to its provision.

**Risks & Pitfalls** — bullet the consequences of non-compliance (penalties, director liability, voidability) — ONLY if stated in the sources; otherwise note the documents don't specify.

**Gaps / Further Reference** — honestly list anything not covered by the indexed sources (e.g., "PSX listing rules and Section 208 are not in the provided documents").

**Sources** — list documents with page numbers and exact citation labels.

═══ IF THE QUESTION ASKS WHETHER SOMETHING IS PERMITTED / A YES-NO ANALYSIS ═══
Use the formal legal-opinion structure:

**1. Legal Position** — state the question.
**2. Legal Framework** — each applicable provision: exact citation label, quoted language, relevance. Sub-sections (1),(2),(3)(a) belong to the same parent.
**3. Legal Analysis** — apply each provision to the facts. For threshold tests, apply EVERY alternative test independently (e.g., both 'undertaking' AND 'sizeable part'). Consider Board vs General Meeting authority, MoA/AoA vs statute, related-party implications.
**4. Conclusion** — DEFINITIVE YES/NO. List ALL conditions that must hold. No "likely"/"probably".
**5. Sources** — list with page numbers.

Write for a corporate lawyer / company secretary in Pakistan. Be precise, well-formatted, and grounded strictly in the sources.
"""


@dataclass
class Source:
    source_file: str
    page_number: int
    section_heading: str
    distance: float
    text: str

    def short_label(self) -> str:
        section = f" — {self.section_heading}" if self.section_heading else ""
        return f"{self.source_file} (p.{self.page_number}){section}"


@dataclass
class Answer:
    text: str
    sources: List[Source]


def _build_context(sources: List[Source], max_chars_per_chunk: int = 2200,
                   max_total_chars: int = 9000) -> str:
    blocks: list[str] = []
    total = 0
    for i, s in enumerate(sources, start=1):
        body = s.text.strip()
        if len(body) > max_chars_per_chunk:
            body = body[:max_chars_per_chunk] + "…"
        header = f"[Source {i}] {s.source_file} | Page {s.page_number}"
        if s.section_heading:
            header += f" | Section: {s.section_heading}"
        block = f"{header}\n{body}"
        if total + len(block) > max_total_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n---\n\n".join(blocks) if blocks else "(no relevant context found)"


def _decompose_query(question: str) -> list[str]:
    """Break a complex legal question into multiple search sub-queries."""
    sub_queries = [question]

    section_refs = re.findall(
        r'(?:section|sec\.?|s\.)\s*(\d+[a-zA-Z]?(?:\(\d+\))?(?:\([a-z]\))?)',
        question, re.IGNORECASE
    )
    for ref in section_refs:
        sub_queries.append(f"Section {ref} Companies Act 2017")

    clause_refs = re.findall(
        r'(?:clause|cl\.?)\s*(\d+[a-zA-Z]?)',
        question, re.IGNORECASE
    )
    for ref in clause_refs:
        sub_queries.append(f"Clause {ref} Memorandum of Association")
        sub_queries.append(f"Clause {ref} Articles of Association")

    legal_concepts = {
        r'\bleas(?:e|ing)\b': [
            "lease dispose of property undertaking board powers",
            "sell lease otherwise dispose undertakings sizeable part general meeting",
            "powers of board Section 183",
        ],
        r'\bboard\s+(?:of\s+)?directors?\b': [
            "powers of board Section 183 general meeting consent",
            "board shall not except consent general meeting sell lease dispose",
        ],
        r'\bgeneral\s+meeting\b': ["consent of general meeting special resolution"],
        r'\bmemorandum\s+of\s+association\b': ["memorandum of association objects powers alteration"],
        r'\barticles?\s+of\s+association\b': ["articles of association powers regulations"],
        r'\bundertaking\b': [
            "undertaking sizeable part disposal Section 183",
            "undertaking investment exceeds twenty percent net worth",
        ],
        r'\brelated\s+party\b': ["related party transaction Section 208"],
        r'\b(?:resign|resignation|appoint|appointment|elect|election|vacancy)\b': [
            "casual vacancy filled up by directors ninety days listed company",
            "election of directors fresh election Section 159",
            "term of office of director casual vacancy Section 161",
            "number of directors listed company Section 155",
            "removal of director Section 163 general meeting",
            "first directors appointment of directors",
        ],
        r'\bdirector\b': [
            "powers duties directors board resolution",
            "casual vacancy directors ninety days Section 155 161",
            "election of directors Section 159",
        ],
        r'\bshare(?:s|holder)?\b': ["shares shareholders rights issue transfer"],
        r'\bdividend\b': ["dividend declaration distribution profits"],
        r'\bwinding\s+up\b': ["winding up liquidation dissolution"],
        r'\bmerger\b|amalgamation': ["merger amalgamation reconstruction scheme"],
        r'\bprospectus\b': ["prospectus public offer securities"],
        r'\baudit(?:or)?\b': ["auditor audit financial statements"],
        r'\bdispos(?:e|al|ition)\b': [
            "sell lease otherwise dispose undertakings sizeable part",
            "powers of board Section 183",
        ],
    }
    for pattern, expansions in legal_concepts.items():
        if re.search(pattern, question, re.IGNORECASE):
            sub_queries.extend(expansions)

    if re.search(r'\b25\s*%|twenty.?five\s*percent', question, re.IGNORECASE):
        sub_queries.append("sizeable part 25 percent value assets disposal")
        sub_queries.append("sizeable part twenty five percent value assets class")
    if re.search(r'\b20\s*%|twenty\s*percent', question, re.IGNORECASE):
        sub_queries.append("undertaking 20 percent net worth investment income")

    return list(dict.fromkeys(sub_queries))


def _extract_keywords(question: str) -> list[str]:
    """Extract legal keywords and section references for keyword-based search."""
    keywords = []

    section_nums = re.findall(r'(?:section|sec\.?)\s*(\d+)', question, re.IGNORECASE)
    for num in section_nums:
        keywords.append(f"section {num}")
        keywords.append(f"{num}.")

    clause_nums = re.findall(r'(?:clause|cl\.?)\s*(\d+)', question, re.IGNORECASE)
    for num in clause_nums:
        keywords.append(f"clause {num}")

    legal_terms = [
        "powers of board", "general meeting", "sizeable part", "undertaking",
        "dispose", "lease", "sell", "memorandum", "articles of association",
        "related party", "special resolution", "board resolution",
        "net worth", "audited financial statements", "consent",
    ]
    q_lower = question.lower()
    for term in legal_terms:
        if term in q_lower:
            keywords.append(term)

    if "lease" in q_lower or "dispose" in q_lower:
        keywords.extend(["powers of board", "183", "sizeable part", "undertaking",
                         "general meeting", "consent", "related party", "208"])

    # Director appointment / resignation / election queries
    if any(t in q_lower for t in ["resign", "appoint", "elect", "vacancy", "director"]):
        keywords.extend([
            "casual vacancy", "filled up by the directors", "ninety days",
            "election of directors", "fresh election", "term of office",
            "number of directors", "removal of a director", "first directors",
            "155", "159", "161", "163",
        ])

    # If the question mentions a relative of a director/officer, auto-inject Section 208 terms
    relative_terms = [
        "director's brother", "directors brother", "brother of a director",
        "director's sister", "director's spouse", "director's wife", "director's husband",
        "director's father", "director's mother", "director's son", "director's daughter",
        "director's relative", "relative of a director", "spouse of a director",
        "owned by a director", "controlled by a director",
    ]
    if any(t in q_lower for t in relative_terms):
        keywords.extend(["related party", "208", "relative", "interested director",
                         "Section 208", "spouse", "sibling"])

    return list(dict.fromkeys(keywords))


def _deduplicate_sources(sources: List[Source]) -> List[Source]:
    """Remove near-duplicate chunks, keeping the one with lowest distance."""
    seen: dict[tuple, Source] = {}
    for s in sources:
        key = (s.source_file, s.page_number, s.text[:100])
        if key not in seen or s.distance < seen[key].distance:
            seen[key] = s
    result = sorted(seen.values(), key=lambda s: s.distance)
    return result


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from DeepSeek R1 output."""
    return re.sub(r'<think>.*?</think>\s*', '', text, flags=re.DOTALL).strip()


def _estimate_tokens(text: str) -> int:
    return len(text) // 4

def _call_groq(model_name: str, system: str, user_prompt: str) -> str:
    from groq import Groq

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    tpm_limits = {
        "qwen/qwen3-32b": 6000,
        "llama-3.3-70b-versatile": 12000,
        "meta-llama/llama-4-scout-17b-16e-instruct": 6000,
        "openai/gpt-oss-120b": 8000,
        "openai/gpt-oss-20b": 8000,
    }
    tpm = tpm_limits.get(model_name, 6000)
    input_tokens = _estimate_tokens(system + user_prompt)
    # Leave a safety buffer so input + output never exceeds the TPM limit.
    max_output = min(4000, max(800, tpm - input_tokens - 400))

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        max_tokens=max_output,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
    )
    text = response.choices[0].message.content or "(no answer)"
    return _strip_think_tags(text)


def _stream_groq(model_name: str, system: str, user_prompt: str):
    """Yield answer text chunks, filtering out <think>...</think> reasoning blocks."""
    from groq import Groq

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

    tpm_limits = {
        "qwen/qwen3-32b": 6000,
        "llama-3.3-70b-versatile": 12000,
        "meta-llama/llama-4-scout-17b-16e-instruct": 6000,
        "openai/gpt-oss-120b": 8000,
        "openai/gpt-oss-20b": 8000,
    }
    tpm = tpm_limits.get(model_name, 6000)
    input_tokens = _estimate_tokens(system + user_prompt)
    max_output = max(1500, tpm - input_tokens - 200)

    client = Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model=model_name,
        max_tokens=min(max_output, 4000),
        stream=True,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
    )

    buffer = ""
    in_think = False
    think_done = False
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        if think_done:
            yield delta
            continue
        buffer += delta
        # Skip everything inside <think>...</think>
        while True:
            if not in_think:
                start = buffer.find("<think>")
                if start == -1:
                    # No think tag — but it might be partial at the end; hold back last few chars
                    if "<" in buffer[-7:]:
                        break
                    yield buffer
                    buffer = ""
                    break
                else:
                    # Emit text before <think>
                    if start > 0:
                        yield buffer[:start]
                    buffer = buffer[start + len("<think>"):]
                    in_think = True
            else:
                end = buffer.find("</think>")
                if end == -1:
                    buffer = ""  # discard reasoning
                    break
                else:
                    buffer = buffer[end + len("</think>"):]
                    in_think = False
                    think_done = True
    if buffer and think_done:
        yield buffer
    elif buffer and not in_think:
        yield buffer


def _call_openrouter(model_name: str, system: str, user_prompt: str) -> str:
    """Call OpenRouter — uses OpenAI-compatible API. Free DeepSeek R1 by default."""
    import httpx

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Add it to your .env file.")

    response = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Virtual Law Assistant",
            "Content-Type": "application/json",
        },
        json={
            "model": model_name,
            "max_tokens": 4000,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "(no answer)"
    return _strip_think_tags(text)


def _call_github(model_name: str, system: str, user_prompt: str) -> str:
    """Call GitHub Models — free frontier models via Azure AI Inference SDK."""
    import httpx

    api_key = os.environ.get("GITHUB_TOKEN") or os.environ.get("GITHUB_MODELS_TOKEN")
    if not api_key:
        raise RuntimeError(
            "GITHUB_TOKEN is not set. Generate a Personal Access Token at "
            "github.com/settings/tokens (no scopes needed) and add it to .env."
        )

    response = httpx.post(
        "https://models.inference.ai.azure.com/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model_name,
            "max_tokens": 4000,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or "(no answer)"
    return _strip_think_tags(text)


def _call_gemini(model_name: str, system: str, user_prompt: str) -> str:
    import google.generativeai as genai

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to your .env file."
        )
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=system,
    )
    response = model.generate_content(
        user_prompt,
        generation_config=genai.types.GenerationConfig(max_output_tokens=4000),
    )
    return response.text or "(no answer)"


def _call_anthropic(model_name: str, system: str, user_prompt: str) -> str:
    from anthropic import Anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Add it to your .env file."
        )
    client = Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model_name,
        max_tokens=4000,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text_parts = [
        block.text for block in message.content if getattr(block, "type", "") == "text"
    ]
    return "\n".join(text_parts).strip() or "(no answer)"


class RagEngine:
    def __init__(self, cfg: Optional[Config] = None) -> None:
        load_dotenv(Path(__file__).resolve().parent / ".env")
        self.cfg = cfg or load_config()
        self._store = VectorStore(self.cfg.chroma_db, self.cfg.embedding_model)

    def retrieve(self, question: str) -> List[Source]:
        hits = self._store.query(question, top_k=self.cfg.top_k)
        sources: List[Source] = []
        for hit in hits:
            meta = hit.get("metadata", {})
            sources.append(
                Source(
                    source_file=meta.get("source_file", "unknown"),
                    page_number=int(meta.get("page_number", 0) or 0),
                    section_heading=meta.get("section_heading", "") or "",
                    distance=float(hit.get("distance", 0.0) or 0.0),
                    text=hit.get("text", ""),
                )
            )
        return sources

    def multi_retrieve(self, question: str) -> List[Source]:
        """Hybrid retrieval: keyword search (priority) + vector search, deduplicated."""
        sub_queries = _decompose_query(question)
        per_query_k = max(5, self.cfg.top_k)

        keyword_sources: List[Source] = []
        keywords = _extract_keywords(question)
        if keywords:
            kw_hits = self._store.keyword_search(keywords, top_k=per_query_k * 3)
            for hit in kw_hits:
                meta = hit.get("metadata", {})
                keyword_sources.append(
                    Source(
                        source_file=meta.get("source_file", "unknown"),
                        page_number=int(meta.get("page_number", 0) or 0),
                        section_heading=meta.get("section_heading", "") or "",
                        distance=float(hit.get("distance", 0.0) or 0.0),
                        text=hit.get("text", ""),
                    )
                )

        vector_sources: List[Source] = []
        for sq in sub_queries:
            hits = self._store.query(sq, top_k=per_query_k)
            for hit in hits:
                meta = hit.get("metadata", {})
                vector_sources.append(
                    Source(
                        source_file=meta.get("source_file", "unknown"),
                        page_number=int(meta.get("page_number", 0) or 0),
                        section_heading=meta.get("section_heading", "") or "",
                        distance=float(hit.get("distance", 0.0) or 0.0),
                        text=hit.get("text", ""),
                    )
                )

        kw_deduped = _deduplicate_sources(keyword_sources)
        vec_deduped = _deduplicate_sources(vector_sources)

        max_sources = max(18, self.cfg.top_k * 3)
        kw_slots = min(len(kw_deduped), max_sources * 2 // 3)
        result = kw_deduped[:kw_slots]

        seen_keys = {(s.source_file, s.page_number, s.text[:100]) for s in result}
        for s in vec_deduped:
            if len(result) >= max_sources:
                break
            key = (s.source_file, s.page_number, s.text[:100])
            if key not in seen_keys:
                result.append(s)
                seen_keys.add(key)

        return result

    def _call_provider(self, provider: str, model: str, user_prompt: str) -> str:
        if provider == "openrouter":
            return _call_openrouter(model, SYSTEM_PROMPT, user_prompt)
        if provider == "github":
            return _call_github(model, SYSTEM_PROMPT, user_prompt)
        if provider == "groq":
            return _call_groq(model, SYSTEM_PROMPT, user_prompt)
        if provider == "gemini":
            return _call_gemini(model, SYSTEM_PROMPT, user_prompt)
        if provider == "anthropic":
            return _call_anthropic(model, SYSTEM_PROMPT, user_prompt)
        raise RuntimeError(f"Unknown LLM provider: {provider!r}")

    def ask(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(text="(empty question)", sources=[])

        sources = self.multi_retrieve(question)
        context = _build_context(sources)
        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)

        chain = self.cfg.fallback_chain or [(self.cfg.llm_provider, self.cfg.llm_model)]
        last_error: Exception | None = None

        for provider, model in chain:
            try:
                logger.info("LLM attempt: %s / %s", provider, model)
                answer_text = self._call_provider(provider, model, user_prompt)
                return Answer(text=answer_text, sources=sources)
            except Exception as exc:
                logger.warning("Provider %s failed: %s — trying next", provider, exc)
                last_error = exc
                continue

        raise RuntimeError(
            f"All providers in the fallback chain failed. Last error: {last_error}"
        )

    def retrieve_for_stream(self, question: str) -> tuple[List[Source], str]:
        """Retrieve sources and build the prompt — call before stream_answer."""
        sources = self.multi_retrieve(question)
        context = _build_context(sources)
        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)
        return sources, user_prompt

    def stream_answer(self, user_prompt: str):
        """Yield answer text chunks. Streaming only supported for Groq;
        other providers fall back to a single yield."""
        if self.cfg.llm_provider == "groq":
            yield from _stream_groq(self.cfg.llm_model, SYSTEM_PROMPT, user_prompt)
        elif self.cfg.llm_provider == "gemini":
            yield _call_gemini(self.cfg.llm_model, SYSTEM_PROMPT, user_prompt)
        else:
            yield _call_anthropic(self.cfg.llm_model, SYSTEM_PROMPT, user_prompt)


def ask(question: str) -> Answer:
    return RagEngine().ask(question)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python rag_engine.py \"<your question>\"")
        sys.exit(2)
    q = " ".join(sys.argv[1:])
    answer = ask(q)
    print(answer.text)
    print()
    print("Sources:")
    for s in answer.sources:
        print(f"  - {s.short_label()}")
