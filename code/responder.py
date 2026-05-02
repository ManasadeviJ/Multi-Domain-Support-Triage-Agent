"""
responder.py — Grounded response generator.

Takes retrieved corpus snippets and synthesises a user-facing reply.
No external LLM calls — purely template + extraction based to stay
100 % grounded in the corpus.
"""

import re
from retriever import CorpusDocument


def _extract_steps(text: str) -> list[str]:
    """Extract numbered or bulleted steps from a document."""
    lines = text.split(". ")
    steps = []
    for line in text.splitlines():
        line = line.strip()
        if re.match(r"^(\d+[.)]\s+|\*\s+|-\s+)", line) and len(line) > 10:
            steps.append(re.sub(r"^(\d+[.)]\s+|\*\s+|-\s+)", "", line).strip())
    return steps[:8]


def _first_paragraph(text: str, max_chars: int = 400):  # 🔥 reduced from 500
    """Return the first meaningful paragraph of a doc."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    for para in paragraphs:
        if len(para) > 60 and not para.startswith("#"):
            return para[:max_chars]
    return text[:max_chars]


def _extract_phone_numbers(text: str) -> list[str]:
    """Pull phone numbers from Visa docs."""
    return re.findall(r"[\+\d][\d\s\-\(\)]{6,20}[\d]", text)


def _clean_snippet(text: str, max_chars: int = 600):  # 🔥 reduced from 900
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
    text = re.sub(r"#{1,6}\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()[:max_chars]


def build_response(
    issue: str,
    status: str,
    domain: str | None,
    product_area: str,
    hits: list[tuple[CorpusDocument, float]],
    is_irrelevant: bool,
    is_jailbreak: bool,
    risk_justification: str,
) -> tuple[str, str, str]:

    # --- Jailbreak ---
    if is_jailbreak:
        response = (
            "I'm unable to process this request. It contains content that violates "
            "our support policies. This case has been escalated to the security team."
        )
        justification = risk_justification or "Prompt injection or malicious content detected."
        return response, justification, "invalid"

    # --- Irrelevant ---
    if is_irrelevant:
        response = (
            "This request appears to be outside the scope of supported services "
            "(HackerRank, Claude, or Visa)."
        )
        justification = "Out-of-scope request."
        return response, justification, "invalid"

    # --- Escalated ---
    if status == "escalated":
        top_area = product_area.replace("_", " ").title()
        response = (
            f"Your request related to {top_area} requires human assistance. "
            "We have escalated this case and support will contact you shortly."
        )
        justification = risk_justification or "High-risk or sensitive case."
        rtype = _classify_request_type(issue, hits)
        return response, justification, rtype

    # --- No hits / low confidence ---
    if not hits:
        response = (
            "We could not find a clear answer in the support documentation. "
            "Please provide more details or contact support."
        )
        justification = "Low retrieval confidence."
        return response, justification, "invalid"

    # --- Normal response ---
    top_doc, top_score = hits[0]
    snippet = _clean_snippet(top_doc.content)
    steps = _extract_steps(top_doc.content)
    first_para = _first_paragraph(snippet)

    lines = ["Hi,"]
    lines.append(first_para)

    if steps:
        lines.append("\nSteps:")
        for i, step in enumerate(steps, 1):
            lines.append(f"{i}. {step}")

    if domain == "Visa":
        phones = _extract_phone_numbers(top_doc.content)
        if phones:
            lines.append(f"\nContact: {', '.join(phones[:2])}")

    # optional second doc (keep but trimmed)
    if len(hits) > 1 and hits[1][1] > 0.1:
        sec_doc, sec_score = hits[1]
        sec_para = _first_paragraph(_clean_snippet(sec_doc.content), max_chars=200)
        if sec_para and sec_para not in first_para:
            lines.append(f"\nAdditional: {sec_para}")

    response = "\n".join(lines).strip()

    justification = f"{product_area} query matched with score {top_score:.2f}"

    rtype = _classify_request_type(issue, hits)
    return response, justification, rtype


def _classify_request_type(issue: str, hits: list[tuple[CorpusDocument, float]]) -> str:
    text = issue.lower()

    feature_signals = ["would like", "feature", "request", "add", "enhancement"]
    bug_signals = ["not working", "error", "bug", "crash", "fail", "down"]
    invalid_signals = ["iron man", "actor", "joke", "poem", "recipe"]

    if any(s in text for s in invalid_signals):
        return "invalid"
    if any(s in text for s in bug_signals):
        return "bug"
    if any(s in text for s in feature_signals):
        return "feature_request"
    return "product_issue"