"""
Python Claim Rules Engine
Checks eligibility, applies sub-limits, deductible, co-payment,
and calculates the estimated payable amount.
"""

from dataclasses import dataclass
from datetime import date, timedelta


PLANS = {
    "silver": {
        "sum_insured": 300_000,
        "room_rent_limit": 3_000,
        "icu_limit": 6_000,
        "copay_pct": 0.20,
        "deductible": 5_000,
        "cataract_limit": 40_000,
        "maternity": None,
        "implant_pct": 0.50,
        "ambulance_limit": 2_500,
    },
    "gold": {
        "sum_insured": 500_000,
        "room_rent_limit": 5_000,
        "icu_limit": 10_000,
        "copay_pct": 0.10,
        "deductible": 3_000,
        "cataract_limit": 40_000,
        "maternity": None,
        "implant_pct": 0.50,
        "ambulance_limit": 2_500,
    },
    "platinum": {
        "sum_insured": 1_000_000,
        "room_rent_limit": None,
        "icu_limit": None,
        "copay_pct": 0.0,
        "deductible": 0,
        "cataract_limit": None,
        "maternity": None,
        "implant_pct": 0.50,
        "ambulance_limit": 2_500,
    },
    "diamond": {
        "sum_insured": 2_500_000,
        "room_rent_limit": None,
        "icu_limit": None,
        "copay_pct": 0.0,
        "deductible": 0,
        "cataract_limit": None,
        "maternity": {"normal": 75_000, "c_section": 125_000},
        "implant_pct": 0.50,
        "ambulance_limit": 2_500,
    },
}

SPECIFIC_DISEASE_WAIT_MONTHS = 24
PRE_EXISTING_WAIT_MONTHS = 36
INITIAL_WAIT_DAYS = 30

EXCLUSIONS = [
    "cosmetic", "aesthetic", "dental (non-accident)", "obesity",
    "weight management", "infertility", "ivf", "iui",
    "sexually transmitted", "self-inflicted", "adventure sports",
    "experimental treatment", "lasik", "hair transplant",
    "refractive error", "stem cell (unproven)",
]

SPECIFIC_DISEASE_LIST = [
    "cataract", "joint replacement", "hernia", "hydrocele",
    "fistula", "piles", "sinuses", "hysterectomy", "tonsils",
    "adenoids", "gall bladder stones", "kidney stones",
    "benign tumour", "cyst", "polyps", "gastric ulcer",
    "duodenal ulcer", "varicose veins", "thyroid",
]


@dataclass
class ClaimInput:
    plan: str
    total_bill: float
    non_admissible: float = 0.0
    actual_room_rent_per_day: float = 0.0
    days_hospitalised: int = 0
    is_day_care: bool = False
    is_emergency: bool = False
    is_maternity: bool = False
    maternity_type: str = ""
    is_cataract: bool = False
    treatment_description: str = ""
    policy_start_date: str = ""
    claim_date: str = ""
    has_pre_existing: bool = False
    is_specific_disease: bool = False
    remaining_sum_insured: float | None = None


@dataclass
class ClaimResult:
    eligible: bool
    denial_reasons: list[str]
    total_bill: float
    admissible_amount: float
    room_rent_adjustment: float
    sub_limit_cap: float | None
    deductible_applied: float
    copay_applied: float
    estimated_payable: float
    plan_details: dict
    warnings: list[str]
    calculation_steps: list[str]
    missing_documents: list[str]

    def to_dict(self) -> dict:
        non_admissible = max(0, self.total_bill - self.admissible_amount - self.room_rent_adjustment)
        labels = ["Insurer Pays", "Co-payment", "Deductible", "Room Rent Adj.", "Non-Admissible"]
        values = [
            self.estimated_payable,
            self.copay_applied,
            self.deductible_applied,
            self.room_rent_adjustment,
            non_admissible,
        ]
        colors = ["#0e9f6e", "#f59e0b", "#6366f1", "#ef4444", "#9ca3af"]

        filtered = [(l, v, c) for l, v, c in zip(labels, values, colors) if v > 0]
        breakdown = {
            "labels": [x[0] for x in filtered],
            "values": [x[1] for x in filtered],
            "colors": [x[2] for x in filtered],
        } if filtered else {"labels": [], "values": [], "colors": []}

        return {
            "eligible": self.eligible,
            "denial_reasons": self.denial_reasons,
            "total_bill": self.total_bill,
            "admissible_amount": self.admissible_amount,
            "room_rent_adjustment": self.room_rent_adjustment,
            "sub_limit_cap": self.sub_limit_cap,
            "deductible_applied": self.deductible_applied,
            "copay_applied": self.copay_applied,
            "estimated_payable": self.estimated_payable,
            "warnings": self.warnings,
            "calculation_steps": self.calculation_steps,
            "missing_documents": self.missing_documents,
            "breakdown": breakdown,
        }


def assess_claim(claim: ClaimInput) -> ClaimResult:
    plan_key = claim.plan.lower().strip()
    if plan_key not in PLANS:
        return ClaimResult(
            eligible=False,
            denial_reasons=[f"Unknown plan '{claim.plan}'. Valid plans: Silver, Gold, Platinum, Diamond."],
            total_bill=claim.total_bill, admissible_amount=0, room_rent_adjustment=0,
            sub_limit_cap=None, deductible_applied=0, copay_applied=0,
            estimated_payable=0, plan_details={}, warnings=[], calculation_steps=[],
            missing_documents=[],
        )

    plan = PLANS[plan_key]
    denial_reasons = []
    warnings = []
    steps = []
    missing_docs = [
        "Signed claim form",
        "Original discharge summary",
        "Original itemised hospital bills",
        "Original pharmacy bills with prescription",
        "KYC documents (Aadhaar/PAN + address proof)",
    ]

    treatment_lower = claim.treatment_description.lower()
    for excl in EXCLUSIONS:
        if excl.split("(")[0].strip() in treatment_lower:
            denial_reasons.append(f"Treatment appears to be excluded: {excl}")

    if claim.is_maternity and plan["maternity"] is None:
        denial_reasons.append(
            f"Maternity is not covered under the {claim.plan} plan. "
            "Only the Diamond plan includes maternity cover."
        )

    if claim.policy_start_date and claim.claim_date:
        try:
            start = date.fromisoformat(claim.policy_start_date)
            claim_dt = date.fromisoformat(claim.claim_date)
            days_since = (claim_dt - start).days

            if days_since < INITIAL_WAIT_DAYS and not claim.is_emergency:
                denial_reasons.append(
                    f"Claim is within the 30-day initial waiting period "
                    f"(policy started {days_since} days ago)."
                )

            if claim.has_pre_existing and days_since < PRE_EXISTING_WAIT_MONTHS * 30:
                denial_reasons.append(
                    f"Pre-existing disease waiting period of {PRE_EXISTING_WAIT_MONTHS} months "
                    "has not been completed."
                )
                missing_docs.append("Previous treatment records for pre-existing condition")

            if claim.is_specific_disease and days_since < SPECIFIC_DISEASE_WAIT_MONTHS * 30:
                denial_reasons.append(
                    f"Specific disease waiting period of {SPECIFIC_DISEASE_WAIT_MONTHS} months "
                    "has not been completed."
                )
        except ValueError:
            warnings.append("Could not parse dates — waiting period check skipped.")

    if denial_reasons:
        return ClaimResult(
            eligible=False, denial_reasons=denial_reasons,
            total_bill=claim.total_bill, admissible_amount=0,
            room_rent_adjustment=0, sub_limit_cap=None,
            deductible_applied=0, copay_applied=0, estimated_payable=0,
            plan_details=plan, warnings=warnings, calculation_steps=[],
            missing_documents=missing_docs,
        )

    amount = claim.total_bill
    steps.append(f"Total hospital bill: ₹{amount:,.0f}")

    if claim.non_admissible > 0:
        amount -= claim.non_admissible
        steps.append(f"Less non-admissible charges: ₹{claim.non_admissible:,.0f} → ₹{amount:,.0f}")

    room_rent_adj = 0.0
    if (
        plan["room_rent_limit"] is not None
        and claim.actual_room_rent_per_day > 0
        and claim.actual_room_rent_per_day > plan["room_rent_limit"]
        and not claim.is_day_care
    ):
        ratio = plan["room_rent_limit"] / claim.actual_room_rent_per_day
        old_amount = amount
        amount = round(amount * ratio, 2)
        room_rent_adj = old_amount - amount
        steps.append(
            f"Room rent proportionate deduction: actual ₹{claim.actual_room_rent_per_day:,.0f}/day "
            f"vs limit ₹{plan['room_rent_limit']:,.0f}/day (ratio {ratio:.2%}) → ₹{amount:,.0f}"
        )
        warnings.append(
            "Room charges exceeded the plan limit. All associated charges were proportionately reduced."
        )

    sub_limit_cap = None
    if claim.is_cataract and plan.get("cataract_limit"):
        if amount > plan["cataract_limit"]:
            sub_limit_cap = plan["cataract_limit"]
            amount = plan["cataract_limit"]
            steps.append(f"Cataract sub-limit applied: capped at ₹{plan['cataract_limit']:,.0f}")

    if claim.is_maternity and plan["maternity"]:
        mat_type = claim.maternity_type.lower().replace("-", "_").replace(" ", "_")
        limit = plan["maternity"].get(mat_type, plan["maternity"].get("normal", 75_000))
        if amount > limit:
            sub_limit_cap = limit
            amount = limit
            steps.append(f"Maternity sub-limit applied: capped at ₹{limit:,.0f} for {claim.maternity_type}")
        missing_docs.append("Pregnancy confirmation certificate and delivery records")

    admissible = amount

    deductible = plan["deductible"]
    if deductible > 0:
        amount = max(0, amount - deductible)
        steps.append(f"Less deductible: ₹{deductible:,.0f} → ₹{amount:,.0f}")

    copay_amount = 0.0
    if plan["copay_pct"] > 0:
        copay_amount = round(amount * plan["copay_pct"], 2)
        amount = round(amount - copay_amount, 2)
        steps.append(
            f"Less co-payment ({plan['copay_pct']:.0%}): ₹{copay_amount:,.0f} → ₹{amount:,.0f}"
        )

    effective_si = claim.remaining_sum_insured if claim.remaining_sum_insured is not None else plan["sum_insured"]
    if amount > effective_si:
        amount = effective_si
        steps.append(f"Capped at remaining sum insured: ₹{effective_si:,.0f}")
        warnings.append("Payable amount was capped at the remaining sum insured for this policy year.")

    steps.append(f"Estimated payable amount: ₹{amount:,.0f}")

    if claim.is_emergency:
        missing_docs.append("FIR copy (if accident-related)")
    if claim.is_day_care:
        missing_docs.append("Day care procedure certificate from hospital")

    return ClaimResult(
        eligible=True,
        denial_reasons=[],
        total_bill=claim.total_bill,
        admissible_amount=admissible,
        room_rent_adjustment=room_rent_adj,
        sub_limit_cap=sub_limit_cap,
        deductible_applied=deductible,
        copay_applied=copay_amount,
        estimated_payable=amount,
        plan_details=plan,
        warnings=warnings,
        calculation_steps=steps,
        missing_documents=missing_docs,
    )
