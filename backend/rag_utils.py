"""RAG utilities for the AuroraStays QnA backend (generated from the project notebook)."""
import json
import os
import re
import time

from langchain_openai import ChatOpenAI

PROPERTY_NAMES = ['ASH-ATL Midtown', 'ASH-BOS Harbor', 'ASH-CHI Loop', 'ASH-DEN Union', 'ASH-MIA Brickell', 'ASH-SEA Pike']

GENERATION_RULES = """Rules:
1. Use only information explicitly stated in the retrieved policy information.
2. Do not use outside knowledge, assumptions, or general hotel-industry practice.
3. Include all information needed to answer the query completely.
4. Do not omit important conditions, deadlines, fees, limits, exceptions, or property-specific details that apply to the query.
5. Focus only on information directly relevant to the user's query.
6. Do not include unrelated information from the retrieved policy information.
7. Answer the specific question directly, starting with the answer itself.
8. Keep the answer concise, clear, and easy for front-desk staff to relay to a guest.
9. Do not invent or guess fees, times, deadlines, amenities, eligibility rules, or procedures. Do not speculate.
10. If the documents do not cover the question or part of it, say plainly which part is not covered and, if the retrieved
    information gives a next step (for example checking the live property profile or contacting the property team), state that step.
11. If nothing relevant was retrieved at all, say: "The available policy documents do not contain enough information to answer this question."
12. If the retrieved information conflicts, clearly mention the conflict."""



def make_llm(model_name="gpt-4o-mini", temperature=0.0, top_p=1.0, max_tokens=512):
    return ChatOpenAI(model=model_name, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                      timeout=60, max_retries=3,
                      openai_api_key=os.getenv("OPENAI_API_KEY"), openai_api_base=os.getenv("OPENAI_API_BASE"))


helper_llm = None   # created on first use, after the environment variables are available


def get_helper_llm():
    global helper_llm
    if helper_llm is None:
        helper_llm = make_llm(max_tokens=300)
    return helper_llm


def invoke_with_retry(llm, prompt, attempts=4):
    """Call the LLM, retrying with back-off: the course API gateway occasionally rejects a valid call (401/429/timeout)."""
    for attempt in range(attempts):
        try:
            return llm.invoke(prompt)
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            wait = 5 * 3 ** attempt                      # 5s, 15s, 45s
            print(f"LLM call failed ({type(exc).__name__}); retrying in {wait}s")
            time.sleep(wait)


def parse_json_list(text):
    """Pull the first JSON list out of an LLM reply (tolerates code fences and extra words)."""
    match = re.search(r"\[.*\]", text, flags=re.S)
    if not match:
        return []
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def rewrite_query(query, llm, property_names=None, n=3):
    """Rewrite a staff question into n short search queries in the wording of the policy documents."""
    prompt = f"""You help search AuroraStay Hotels policy documents.
Rewrite the staff question below into {n} short search queries that use the wording of hotel policy documents
(for example: quiet hours, noise complaint, cancellation deadline, rate plan, Flexible rate, Advance Purchase,
no-show, pet fee, service animal, parking, breakfast, incidental hold, folio, refund dispute, escalation, late checkout).
Each query should target a different piece of information the answer needs.
Only if the question itself names a city or hotel, use the matching property name from this list: {", ".join(property_names or PROPERTY_NAMES)}.
Never add a property name or code that the question does not mention.
Return only a JSON list of strings.

Question: {query}"""
    queries = [q for q in parse_json_list(invoke_with_retry(llm, prompt).content) if isinstance(q, str) and q.strip()]
    return queries[:n]


def fused_search(queries, vectorstore, per_query_k=8, rrf_k=60):
    """Search with every query and merge the ranked lists with reciprocal rank fusion."""
    scores, found = {}, {}
    for q in queries:
        for rank, doc in enumerate(vectorstore.similarity_search(q, k=per_query_k)):
            found[doc.page_content] = doc
            scores[doc.page_content] = scores.get(doc.page_content, 0.0) + 1.0 / (rrf_k + rank + 1)
    return [found[key] for key in sorted(scores, key=scores.get, reverse=True)]


def filter_relevant(query, candidates, llm, max_keep=6, min_keep=3):
    """Ask the LLM which candidate passages are needed to answer; keep them in the order it gives."""
    numbered = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(candidates))
    prompt = f"""Below is a staff question and numbered passages from AuroraStay Hotels policy documents.
Select the passages that contain information needed to answer the question: the governing rule, the specific
property values asked about, and any condition, exception, or next step that applies.
Do not select passages about other topics or other properties.
When a passage might be needed, include it: a missing rule is worse than one extra passage.
Return only a JSON list of passage numbers, most useful first, at most {max_keep}. Return [] if none are relevant.

Question: {query}

Passages:
{numbered}"""
    ids = []
    for value in parse_json_list(invoke_with_retry(llm, prompt).content):
        try:
            i = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(candidates) and i not in ids:
            ids.append(i)
    ids = ids[:max_keep]
    for i in range(len(candidates)):                       # never answer from an empty or one-passage context
        if len(ids) >= min_keep:
            break
        if i not in ids:
            ids.append(i)
    return [candidates[i] for i in ids]


def property_matches(queries, vectorstore):
    """Exact-match lookup: every chunk that mentions a property code named in the queries (e.g. ASH-SEA)."""
    codes = set(re.findall(r"ASH-[A-Z]{3}", " ".join(queries)))
    if not codes:
        return []
    return [d for d in vectorstore.docstore._dict.values() if any(code in d.page_content for code in codes)]


def format_chunk(doc):
    return f"Content:\n{doc.page_content}\n\nMetadata:\n{doc.metadata}"


def generate(query, retrieved_chunks, model):
    """Answer `query` using only `retrieved_chunks`."""
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""
You are an AI assistant that helps AuroraStay Hotels staff answer guest questions about hotel policies.

User Query:
{query}

Retrieved Policy Information:
{context}

{GENERATION_RULES}

Answer:
"""
    return invoke_with_retry(model, prompt)


def retrieve(query: str, k: int = 6, vectorstore=None, candidates: int = 16) -> list[str]:
    """Query rewriting -> fused search -> LLM relevance filter (at most k chunks)."""
    llm = get_helper_llm()
    queries = [query] + rewrite_query(query, llm)
    pool = list({d.page_content: d for d in property_matches(queries, vectorstore) + fused_search(queries, vectorstore)}.values())
    pool = pool[:candidates]
    return [format_chunk(d) for d in filter_relevant(query, pool, llm, max_keep=k)]


def rag(query: str, k: int = 6, model_name: str = "gpt-4o-mini", temperature: float = 0.0,
        top_p: float = 1.0, max_tokens: int = 512, vectorstore=None):
    """Full pipeline. Returns (answer, retrieved_chunks)."""
    model = make_llm(model_name, temperature, top_p, max_tokens)
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, model=model)
    return answer.content, retrieved_chunks
