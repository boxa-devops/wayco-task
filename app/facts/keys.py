"""The canonical fact vocabulary -- one enum, and nothing else.

Every fact in the system is keyed by a member of `FactKey`: the tool schemas
the agent calls, the document extractors, the resolver, the domain functions
and the eval personas all name the same strings. That single vocabulary is
what makes a fact from a voice call and a fact from a police report
comparable enough to be in conflict with each other.

Deterministic by construction: this module is a `StrEnum` and a display-order
tuple. It imports nothing but `enum`, holds no state and runs no logic, so
every other module in `app/facts/` and `app/domain/` can depend on it without
inheriting a database, a network call or a clock. Adding a key here is the
only way to widen what the system can record -- `store.write_fact()` rejects
anything else -- which keeps the vocabulary reviewable in one screen.
"""

from __future__ import annotations

import enum


class FactKey(enum.StrEnum):
    """The canonical fact vocabulary. Nothing enters `case_facts` unless it
    is one of these -- the enum is the schema for the value layer.

    Declaration order is display/report order. Grouping is by comment only;
    a group column would be dead weight until something needs to render it.
    """

    # --- incident ------------------------------------------------------
    DATE_OF_LOSS = "date_of_loss"
    INCIDENT_STATE = "incident_state"
    INCIDENT_CITY = "incident_city"
    CASE_TYPE = "case_type"
    POLICE_REPORT_FILED = "police_report_filed"
    POLICE_REPORT_NUMBER = "police_report_number"
    VEHICLE_TOWED = "vehicle_towed"

    # --- liability -----------------------------------------------------
    AT_FAULT_PARTY = "at_fault_party"
    LIABILITY_CLARITY = "liability_clarity"
    CLAIMANT_FAULT_PCT = "claimant_fault_pct"
    INDEPENDENT_WITNESSES = "independent_witnesses"
    CITED_BY_POLICE = "cited_by_police"

    # --- injury --------------------------------------------------------
    BODY_PARTS_INJURED = "body_parts_injured"
    AMBULANCE_TAKEN = "ambulance_taken"
    ER_VISITED = "er_visited"
    IMAGING_DONE = "imaging_done"
    SURGERY_RECOMMENDED = "surgery_recommended"
    PRIOR_INJURY_SAME_BODY_PART = "prior_injury_same_body_part"

    # --- treatment -----------------------------------------------------
    CURRENTLY_TREATING = "currently_treating"
    TREATING_PROVIDER = "treating_provider"
    FIRST_TREATMENT_DATE = "first_treatment_date"
    LAST_TREATMENT_DATE = "last_treatment_date"
    TREATMENT_GAP_DAYS = "treatment_gap_days"
    HAS_HEALTH_INSURANCE = "has_health_insurance"

    # --- damages -------------------------------------------------------
    MEDICAL_SPECIALS_TO_DATE = "medical_specials_to_date"
    PROJECTED_TREATMENT_COST = "projected_treatment_cost"
    LOST_WAGES = "lost_wages"
    EMPLOYMENT_STATUS = "employment_status"

    # --- coverage ------------------------------------------------------
    DEFENDANT_INSURER = "defendant_insurer"
    DEFENDANT_CLAIM_NUMBER = "defendant_claim_number"
    DEFENDANT_POLICY_LIMITS = "defendant_policy_limits"
    CLAIMANT_HAS_UM_UIM = "claimant_has_um_uim"
    UM_UIM_LIMITS = "um_uim_limits"
    DEFENDANT_COMMERCIAL = "defendant_commercial"

    # --- intake --------------------------------------------------------
    CLAIMANT_NAME = "claimant_name"
    CLAIMANT_PHONE = "claimant_phone"
    ALREADY_REPRESENTED = "already_represented"
    PRIOR_ATTORNEY_NAME = "prior_attorney_name"
    PREFERRED_LANGUAGE = "preferred_language"
    BEST_CALLBACK_TIME = "best_callback_time"


KEY_ORDER: dict[FactKey, int] = {k: i for i, k in enumerate(FactKey)}
"""Declaration order, for stable sorting of report/review output."""
