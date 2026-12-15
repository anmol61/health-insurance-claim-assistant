"""
Orchestration layer — ties together the retriever, rules engine,
and Azure OpenAI to produce grounded claim assessments.
"""

import json
import re
import ssl
import httpx
import truststore
from openai import OpenAI
from retriever import PolicyRetriever
from rules_engine import ClaimInput, assess_claim, PLANS
import config


SYSTEM_PROMPT = """\
You are a Health Insurance Claim Assistant for the "Health Shield Plus" policy by Synthetic Insurance Co.
Your job is to help policyholders understand their coverage and get a preliminary assessment of their claims.

IMPORTANT RULES:
1. Base ALL answers on the policy evidence provided below. Never make up policy terms.
2. When the user provides claim details (bill amount, plan, treatment), use the RULES ENGINE RESULTS to give a precise calculation.
3. Always cite the source document when referencing specific policy terms.
4. Clearly state that this is a PRELIMINARY assessment and not a final insurer approval.
5. If information is missing, ask the user for it politely.
6. Use ₹ (Indian Rupee) for all amounts.
7. Format amounts with commas (e.g., ₹2,50,000).
8. When listing documents, present them as a checklist.
9. Be empathetic and professional — the user may be dealing with a stressful medical situation.
"""


def build_context(policy_chunks: list[dict], rules_result=None, claim_input: ClaimInput | None = None) -> str:
    parts = []

    parts.append("=== RETRIEVED POLICY EVIDENCE ===")
    for i, chunk in enumerate(policy_chunks, 1):
        parts.append(f"\n[Source {i}: {chunk['source']} | Relevance: {chunk['score']:.3f}]")
        parts.append(chunk["text"])

    if rules_result:
        parts.append("\n=== RULES ENGINE RESULTS ===")
        if rules_result.eligible:
            parts.append("Status: ELIGIBLE (preliminary)")
            parts.append("\nCalculation Steps:")
            for step in rules_result.calculation_steps:
                parts.append(f"  • {step}")
            if rules_result.warnings:
                parts.append("\nWarnings:")
                for w in rules_result.warnings:
                    parts.append(f"  ⚠ {w}")
        else:
            parts.append("Status: NOT ELIGIBLE")
            parts.append("\nReasons:")
            for r in rules_result.denial_reasons:
                parts.append(f"  ✗ {r}")

        parts.append("\nRequired Documents:")
        for doc in rules_result.missing_documents:
            parts.append(f"  □ {doc}")

    return "\n".join(parts)


def try_extract_claim(message: str) -> ClaimInput | None:
    amount_match = re.search(r"₹?\s*([\d,]+(?:\.\d+)?)", message.replace(",", ""))
    plan_match = re.search(r"\b(silver|gold|platinum|diamond)\b", message, re.IGNORECASE)

    if not amount_match or not plan_match:
        return None

    amount = float(amount_match.group(1).replace(",", ""))
    plan = plan_match.group(1).lower()

    claim = ClaimInput(plan=plan, total_bill=amount)

    if re.search(r"\broom\s*rent\b.*?₹?\s*([\d,]+)", message, re.IGNORECASE):
        rr_match = re.search(r"\broom\s*rent\b.*?₹?\s*([\d,]+)", message, re.IGNORECASE)
        claim.actual_room_rent_per_day = float(rr_match.group(1).replace(",", ""))

    days_match = re.search(r"(\d+)\s*days?", message, re.IGNORECASE)
    if days_match:
        claim.days_hospitalised = int(days_match.group(1))

    claim.is_day_care = bool(re.search(r"\bday\s*care\b", message, re.IGNORECASE))
    claim.is_emergency = bool(re.search(r"\bemergenc", message, re.IGNORECASE))
    claim.is_maternity = bool(re.search(r"\b(maternit|pregnan|deliver|c-section|caesarean)\b", message, re.IGNORECASE))
    claim.is_cataract = bool(re.search(r"\bcataract\b", message, re.IGNORECASE))
    claim.has_pre_existing = bool(re.search(r"\bpre-?existing\b", message, re.IGNORECASE))

    if claim.is_maternity:
        if re.search(r"\b(c-section|caesarean|cesarean)\b", message, re.IGNORECASE):
            claim.maternity_type = "c_section"
        else:
            claim.maternity_type = "normal"

    cosmetic_kw = ["cosmetic", "aesthetic", "rhinoplasty", "hair transplant", "lasik"]
    for kw in cosmetic_kw:
        if kw in message.lower():
            claim.treatment_description = kw
            break

    non_admissible_match = re.search(r"non[- ]admissible.*?₹?\s*([\d,]+)", message, re.IGNORECASE)
    if non_admissible_match:
        claim.non_admissible = float(non_admissible_match.group(1).replace(",", ""))

    copay_match = re.search(r"co-?pay(?:ment)?.*?(\d+)%", message, re.IGNORECASE)
    if copay_match:
        pass

    return claim


class ChatEngine:
    def __init__(self):
        ssl_ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        http_client = httpx.Client(verify=ssl_ctx)
        self.client = OpenAI(
            base_url=f"{config.AZURE_OPENAI_ENDPOINT}/v1",
            api_key=config.AZURE_OPENAI_API_KEY,
            http_client=http_client,
        )
        self.retriever = PolicyRetriever(self.client)

    def _prepare(self, user_message: str, chat_history: list[dict] | None = None):
        policy_chunks = self.retriever.retrieve(user_message)

        claim_input = try_extract_claim(user_message)
        rules_result = None
        if claim_input:
            rules_result = assess_claim(claim_input)

        context = build_context(policy_chunks, rules_result, claim_input)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if chat_history:
            messages.extend(chat_history)

        messages.append({
            "role": "user",
            "content": f"{user_message}\n\n---\n[INTERNAL CONTEXT — Do not reveal raw data to user]\n{context}",
        })

        return messages, rules_result

    def answer(self, user_message: str, chat_history: list[dict] | None = None) -> str:
        messages, _ = self._prepare(user_message, chat_history)

        response = self.client.chat.completions.create(
            model=config.AZURE_OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
        )

        return response.choices[0].message.content

    def stream_answer(self, user_message: str, chat_history: list[dict] | None = None):
        messages, rules_result = self._prepare(user_message, chat_history)

        stream = self.client.chat.completions.create(
            model=config.AZURE_OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield ("token", chunk.choices[0].delta.content)

        rules_dict = rules_result.to_dict() if rules_result else None
        yield ("done", rules_dict)
