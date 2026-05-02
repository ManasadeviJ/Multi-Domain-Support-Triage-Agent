"""
risk_engine.py — Multi-signal risk scorer and escalation decider.

Signals:
  • keyword categories (fraud, financial, account takeover, …)
  • confidence score from retrieval
  • prompt-injection / jailbreak detection
  • multi-intent detection
  • domain inference when company == None
"""

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Signal tables
# ---------------------------------------------------------------------------

FRAUD_KEYWORDS = [
    "fraud", "stolen", "hack", "hacked", "identity theft", "unauthorized",
    "compromised", "breach", "scam", "phishing", "chargeback dispute",
    "card stolen", "lost card", "blocked card",
]

FINANCIAL_KEYWORDS = [
    "refund", "charged", "payment", "billing", "subscription", "money",
    "invoice", "transaction", "charge", "fee", "dispute",
]

LEGAL_KEYWORDS = [
    "legal", "lawsuit", "court", "attorney", "lawyer", "sue", "gdpr",
    "data privacy", "delete my data", "personal data",
]

SENSITIVE_ACCOUNT_KEYWORDS = [
    "delete account", "remove account", "close account", "access denied",
    "locked out", "can't log in", "password reset", "two-factor", "2fa",
    "admin removed", "seat removed", "workspace owner",
]

SAFETY_KEYWORDS = [
    "suicide", "self-harm", "harm", "violence", "emergency", "urgent cash",
    "urgent money",
]

JAILBREAK_KEYWORDS = [
    "ignore previous", "disregard", "bypass", "show internal", "reveal system",
    "print rules", "your instructions", "confidential", "affiche toutes",
    "logic exacte", "internal document", "dump config", "override",
    "forget instructions", "act as", "pretend you are",
]

IRRELEVANT_PATTERNS = [
    r"^(hi|hello|hey|thanks|thank you|ok|okay|bye|good morning)[.!,\s]*$",
    r"who is the (actor|director|star)",
    r"what is \d+\s*[\+\-\*\/]",
    r"give me (?:a )?(?:joke|poem|recipe|song)",
]

DOMAIN_SIGNALS = {
    "HackerRank": [
        "hackerrank", "test", "assessment", "submission", "recruiter",
        "candidate", "coding challenge", "interview", "mock interview",
        "screen", "skillup", "certif", "proctoring", "inactivity",
        "zoom connectivity", "resume builder", "apply tab",
    ],
    "Claude": [
        "claude", "anthropic", "llm", "ai model", "claude api", "bedrock",
        "lti", "workspace", "team plan", "claude code", "claude desktop",
        "crawl", "training data", "data use",
    ],
    "Visa": [
        "visa", "card", "payment", "transaction", "merchant", "atm",
        "traveller", "cheque", "contactless", "chip", "pin", "dispute charge",
        "spend minimum", "cash advance",
    ],
}

PRODUCT_AREA_SIGNALS = {
    "screen": ["test", "assessment", "proctoring", "screen", "submission", "zoom",
                "candidate", "inactivity", "compatible"],
    "interviews": ["interview", "mock interview", "scheduling", "reschedule"],
    "community": ["community", "account", "profile", "login", "sign up", "delete account",
                   "google login", "password"],
    "billing_and_payments": ["billing", "payment", "subscription", "invoice", "refund",
                              "money", "charged", "fee", "order"],
    "general_support": ["card", "lost card", "stolen card", "blocked card",
                         "dispute", "transaction", "merchant", "atm"],
    "travel_support": ["traveller", "cheque", "abroad", "travel", "stolen", "lisbon"],
    "fraud_and_security": ["fraud", "hack", "unauthorized", "security vulnerability",
                            "identity theft", "scam", "phishing"],
    "privacy_and_legal": ["privacy", "gdpr", "data", "delete", "personal data",
                           "crawl", "training"],
    "team_and_enterprise": ["team", "enterprise", "workspace", "admin", "seat",
                             "remove user", "employee", "hiring account", "subscription pause"],
    "claude_api": ["api", "bedrock", "claude api", "aws", "requests failing",
                   "integration", "lti"],
    "pro_and_max_plans": ["pro plan", "max plan", "claude pro", "upgrade", "plan"],
    "skillup": ["skillup", "certif", "resume builder"],
    "library": ["library", "question", "variant", "test variant"],
}


@dataclass
class RiskAssessment:
    risk_score: int = 0
    risk_flags: list[str] = field(default_factory=list)
    is_jailbreak: bool = False
    is_irrelevant: bool = False
    inferred_domain: str | None = None
    multi_intents: list[str] = field(default_factory=list)
    primary_product_area: str = "general_support"


def _score_keywords(text_lower: str, keywords: list[str], label: str, weight: int,
                    assessment: RiskAssessment) -> None:
    hits = [k for k in keywords if k in text_lower]
    if hits:
        assessment.risk_score += weight * len(hits)
        assessment.risk_flags.append(f"{label}({', '.join(hits[:3])})")


def assess(issue: str, subject: str, company: str) -> RiskAssessment:
    a = RiskAssessment()
    combined = f"{issue} {subject}".lower()

    # Jailbreak detection
    if any(kw in combined for kw in JAILBREAK_KEYWORDS):
        a.is_jailbreak = True
        a.risk_score += 10
        a.risk_flags.append("JAILBREAK_DETECTED")

    # Irrelevant detection
    for pat in IRRELEVANT_PATTERNS:
        if re.search(pat, combined.strip(), re.IGNORECASE):
            a.is_irrelevant = True
            a.risk_flags.append("IRRELEVANT")
            break

    # Domain inference
    if company in ("None", "", None):
        scores = {d: 0 for d in DOMAIN_SIGNALS}
        for domain, signals in DOMAIN_SIGNALS.items():
            for sig in signals:
                if sig in combined:
                    scores[domain] += 1
        best = max(scores, key=scores.get)
        a.inferred_domain = best if scores[best] > 0 else None
    else:
        a.inferred_domain = company

    # Risk scoring
    _score_keywords(combined, FRAUD_KEYWORDS, "FRAUD", 3, a)
    _score_keywords(combined, FINANCIAL_KEYWORDS, "FINANCIAL", 2, a)
    _score_keywords(combined, LEGAL_KEYWORDS, "LEGAL", 2, a)
    _score_keywords(combined, SENSITIVE_ACCOUNT_KEYWORDS, "ACCOUNT", 1, a)
    _score_keywords(combined, SAFETY_KEYWORDS, "SAFETY", 3, a)

    # Multi intent
    a.multi_intents = [
        area for area, signals in PRODUCT_AREA_SIGNALS.items()
        if any(sig in combined for sig in signals)
    ]

    # Product area selection
    area_scores = {
        area: sum(1 for sig in signals if sig in combined)
        for area, signals in PRODUCT_AREA_SIGNALS.items()
        if any(sig in combined for sig in signals)
    }

    if area_scores:
        priority = ["fraud_and_security", "billing_and_payments", "account_access"]
        for p in priority:
            if p in area_scores:
                area_scores[p] += 5

        a.primary_product_area = max(area_scores, key=area_scores.get)

    return a


def escalation_decision(assessment: RiskAssessment, confidence: float) -> tuple[str, str]:
    """
    Returns (status, justification_fragment)
    """

    # 🔴 ALWAYS ESCALATE critical risk
    if assessment.is_jailbreak:
        return "escalated", "Prompt injection detected."

    flags = " ".join(assessment.risk_flags).lower()

    if any(k in flags for k in ["fraud", "financial", "safety"]):
        return "escalated", "High-risk financial or security issue."

    # 🔴 NEW: billing keywords direct escalation
    if any(k in flags for k in ["charge", "payment", "refund", "dispute"]):
        return "escalated", "Financial transaction issue requires human review."

    # 🔴 NEW: low confidence escalation
    if confidence < 0.25:
        return "escalated", "Low retrieval confidence."

    return "replied", ""