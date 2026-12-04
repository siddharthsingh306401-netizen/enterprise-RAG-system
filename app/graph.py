"""Retrieval and response flow for knowledge chat."""

from app.aws import answer, embed
from app.config import settings
from app.guardrails import check_evidence, check_output
from app.vector import search


NO_EVIDENCE_ANSWER = "I couldn't find an authorized answer in the available documents."


def chat(principal, question, history=None):
    """Answer from passages the principal is allowed to access."""
    query_vector = embed(question)
    matches = search(
        principal.tenant,
        query_vector,
        principal.groups,
        principal.subject,
        limit=5,
    )

    threshold = settings().min_relevance
    sources = []
    passages = []
    for match in matches:
        score = float(match.get("score") or 0.0)
        metadata = match.get("metadata") or {}
        passage = str(metadata.get("text") or "").strip()
        if score < threshold or not passage:
            continue

        title = str(metadata.get("title") or "Untitled document")
        page = metadata.get("page")
        citation = len(sources) + 1
        label = f"{title}, page {page}" if page is not None else title
        passages.append(f"[{citation}] {label}\n{check_evidence(passage)}")
        sources.append({
            "document_id": metadata.get("document_id"),
            "title": title,
            "page": page,
            "text": passage,
            "score": score,
        })

    if not passages:
        return {"answer": NO_EVIDENCE_ANSWER, "sources": []}

    response = answer(question, "\n\n".join(passages), history=history)
    return {"answer": check_output(response), "sources": sources}
