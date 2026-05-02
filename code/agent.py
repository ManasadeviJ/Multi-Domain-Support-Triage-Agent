"""
agent.py — Support triage agent orchestrator.

Pipeline:
  1. Understanding Layer  — domain inference + intent detection
  2. Safety Layer         — risk scoring + escalation gate
  3. Retrieval Layer      — TF-IDF corpus retrieval (domain-filtered)
  4. Response Layer       — grounded answer synthesis

Usage:
  from agent import TriageAgent
  agent = TriageAgent()
  result = agent.triage(issue, subject, company)
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from retriever import Retriever, load_corpus
from risk_engine import assess, escalation_decision
from responder import build_response


class TriageAgent:
    def __init__(self):
        print("[agent] Loading corpus …", flush=True)
        self.docs = load_corpus()
        print(f"[agent] Loaded {len(self.docs)} documents", flush=True)
        self.retriever = Retriever(self.docs)
        print("[agent] Retriever ready", flush=True)

    def triage(self, issue: str, subject: str, company: str) -> dict:

        # ------------------------------------------------------------------
        # 1. UNDERSTANDING LAYER
        # ------------------------------------------------------------------
        risk = assess(issue, subject, company)

        effective_domain = risk.inferred_domain

        if not effective_domain and company not in ("None", "", None):
            effective_domain = company

        # ------------------------------------------------------------------
        # 2. SAFETY LAYER
        # ------------------------------------------------------------------
        query_text = f"{subject} {issue}".strip()

        hits = self.retriever.query(
            query_text,
            top_k=5,
            domain_filter=effective_domain,
        )

        top_confidence = hits[0][1] if hits else 0.0

        status, esc_reason = escalation_decision(risk, top_confidence)

        if status == "escalated":
            if risk.risk_score < 5 and not risk.is_jailbreak:
                status = "replied"
                esc_reason = ""

        # Hard override: jailbreak
        if risk.is_jailbreak:
            status = "escalated"

        # Policy override
        _issue_lower = issue.lower()
        if ("restore" in _issue_lower or "grant access" in _issue_lower) and (
            "not the" in _issue_lower and ("owner" in _issue_lower or "admin" in _issue_lower)
        ):
            status = "escalated"
            esc_reason = (
                "Cannot restore workspace access for non-admin/non-owner users. "
                "Account changes require admin authorization — escalated."
            )

        # ------------------------------------------------------------------
        # 3. PRODUCT AREA
        # ------------------------------------------------------------------
        product_area = risk.primary_product_area

        if status == "replied" and hits and hits[0][1] > 0.1:
            corpus_area = hits[0][0].product_area
            if corpus_area not in ("general", "index", "support", ""):
                product_area = corpus_area

        # ------------------------------------------------------------------
        # 4. RESPONSE LAYER
        # ------------------------------------------------------------------
        response, justification, request_type = build_response(
            issue=issue,
            status=status,
            domain=effective_domain,
            product_area=product_area,
            hits=hits,
            is_irrelevant=risk.is_irrelevant,
            is_jailbreak=risk.is_jailbreak,
            risk_justification=esc_reason,
        )

        return {
            "status": status,
            "product_area": product_area,
            "response": response,
            "justification": justification,
            "request_type": request_type,
        }