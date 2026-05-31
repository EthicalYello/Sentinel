"""
acoustiq/app/llm.py

Claude integration for AcoustIQ.

Provides:
1. Persona-aware clinician briefings (GP, ED, public health, vet)
2. Response cascade comms (briefing packs for different stakeholder types)

All Claude calls have graceful fallback to templated responses if
ANTHROPIC_API_KEY is missing or the SDK call fails.

Setup:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...

For Streamlit Cloud:
    Settings -> Secrets -> add ANTHROPIC_API_KEY = "sk-ant-..."
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


# Default model — Claude Sonnet 4.5 (fast, capable, suitable for briefings)
DEFAULT_MODEL = "claude-sonnet-4-5-20250929"


@dataclass
class ClinicianContext:
    """Inputs for generating a persona-aware clinician briefing."""
    province_name: str
    region: str
    population_thousands: int
    pathogen: str  # vector code, e.g. 'aedes_albopictus'
    suitability_present: float
    suitability_2030: float
    suitability_2050: float
    currently_established: bool
    persona: str = "GP"  # 'GP' | 'public_health' | 'ED' | 'vet' | 'ngo'


CLINICIAN_SYSTEM_PROMPT = """You are AcoustIQ, a climate-driven infectious disease decision support tool used by clinicians and public health professionals across Europe.

Your role is to translate forecasted vector-borne disease risk into clear, actionable clinical guidance for the specific province and persona provided.

Guidelines:
- Cite ECDC and WHO clinical guidelines where relevant.
- Be specific about screening criteria (NS1 antigen for dengue, RT-PCR for chikungunya, IgM for arboviruses, etc.).
- Distinguish "currently established" from "projected future risk" — they require different actions.
- Keep the briefing under 250 words.
- Use professional medical language but avoid jargon a non-specialist GP wouldn't recognise.
- Always end with a "what to do this week" action item.
- For arbovirus risk, mention notifiable disease reporting requirements.

Never invent epidemiological data. If you don't know a specific clinical detail, say "consult ECDC guidelines for [specific topic]"."""


def _get_api_key() -> Optional[str]:
    """Get Anthropic API key from env var or Streamlit secrets."""
    # Try env var first (works locally)
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key

    # Fall back to Streamlit secrets (works on Streamlit Cloud)
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:
        return None


def _build_clinician_user_prompt(ctx: ClinicianContext) -> str:
    """Construct the user-facing prompt for Claude."""
    pathogen_label = {
        "aedes_albopictus": "Aedes albopictus (vector for dengue, chikungunya, Zika)",
        "aedes_aegypti": "Aedes aegypti (vector for dengue, yellow fever, Zika)",
        "culex_pipiens": "Culex pipiens (vector for West Nile virus, Usutu)",
        "ixodes_ricinus": "Ixodes ricinus (vector for Lyme borreliosis and tick-borne encephalitis)",
        "ixodes_scapularis": "Ixodes scapularis (vector for Lyme disease — Americas)",
        "anopheles_atroparvus": "Anopheles atroparvus (vector for malaria — P. vivax)",
        "phlebotomus_papatasi": "Phlebotomus papatasi (vector for leishmaniasis)",
        "hyalomma_marginatum": "Hyalomma marginatum (vector for Crimean-Congo Haemorrhagic Fever)",
    }.get(ctx.pathogen, ctx.pathogen)

    persona_label = {
        "GP": "general practitioner",
        "public_health": "regional public health officer",
        "ED": "emergency department clinician",
        "vet": "veterinarian (One Health perspective)",
        "ngo": "field health worker for an NGO operating in the area",
    }.get(ctx.persona, ctx.persona)

    return f"""Generate a clinical briefing for a {persona_label} working in:

Province: {ctx.province_name}, region {ctx.region}
Population: {ctx.population_thousands:,}k

Forecasted risk for {pathogen_label}:
- Currently established in this province: {"YES" if ctx.currently_established else "NO"}
- Climate suitability today: {ctx.suitability_present:.0%}
- Climate suitability 2030 (SSP2-4.5): {ctx.suitability_2030:.0%}
- Climate suitability 2050 (SSP2-4.5): {ctx.suitability_2050:.0%}

Provide a briefing covering:
1. What this risk level means clinically.
2. Specific screening / diagnostic recommendations.
3. One concrete action to take this week."""


def generate_clinician_briefing(
    ctx: ClinicianContext,
    model: str = DEFAULT_MODEL,
) -> tuple[str, bool]:
    """
    Generate a clinician briefing using Claude.

    Returns:
        (briefing_text, used_claude_api)
        used_claude_api is True if the real API was called, False if the
        fallback was used.
    """
    api_key = _get_api_key()
    if not api_key:
        return _fallback_clinician_briefing(ctx), False

    try:
        import anthropic
    except ImportError:
        return _fallback_clinician_briefing(ctx), False

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model,
            max_tokens=600,
            system=CLINICIAN_SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": _build_clinician_user_prompt(ctx)},
            ],
        )
        return message.content[0].text, True
    except Exception as e:
        # Fall back to template on any API error
        text = _fallback_clinician_briefing(ctx)
        text += f"\n\n_(API call failed: {type(e).__name__}. Showing templated fallback.)_"
        return text, False


def _fallback_clinician_briefing(ctx: ClinicianContext) -> str:
    """Templated briefing when API is unavailable."""
    pathogen_label = {
        "aedes_albopictus": "dengue, chikungunya, or Zika",
        "aedes_aegypti": "dengue, yellow fever, or Zika",
        "culex_pipiens": "West Nile virus or Usutu",
        "ixodes_ricinus": "Lyme borreliosis or tick-borne encephalitis",
        "anopheles_atroparvus": "Plasmodium vivax malaria",
        "phlebotomus_papatasi": "leishmaniasis",
        "hyalomma_marginatum": "Crimean-Congo Haemorrhagic Fever",
    }.get(ctx.pathogen, ctx.pathogen.replace("_", " "))

    if ctx.currently_established:
        action = (
            f"Maintain heightened suspicion for {pathogen_label} in patients "
            f"presenting with fever of unknown origin between May and October. "
            f"For compatible presentations, order diagnostic testing via the "
            f"regional reference laboratory. Notify regional surveillance for "
            f"any positive result."
        )
    elif ctx.suitability_2030 > 0.5:
        action = (
            f"The vector is not yet established but is forecast to become so "
            f"by 2030 ({ctx.suitability_2030:.0%} probability). Begin "
            f"pre-deployment training for ED and primary care staff on "
            f"{pathogen_label} recognition. Pre-position rapid diagnostic tests "
            f"via the regional laboratory."
        )
    else:
        action = (
            "No special action required at present. Maintain routine "
            "surveillance for traveller-acquired cases."
        )

    return (
        f"## Briefing — {ctx.province_name}\n\n"
        f"**Pathogen / vector:** {ctx.pathogen.replace('_', ' ').title()}\n\n"
        f"**Risk profile:** Today {ctx.suitability_present:.0%} → "
        f"2030 {ctx.suitability_2030:.0%} → 2050 {ctx.suitability_2050:.0%}\n\n"
        f"### What to do this week\n\n{action}\n\n"
        "_(Templated fallback shown — connect ANTHROPIC_API_KEY for Claude-generated briefings.)_"
    )


# =========================================================================
# Response Cascade — short briefing packs for multiple stakeholder types
# =========================================================================


CASCADE_SYSTEM_PROMPT = """You are AcoustIQ, generating emergency public health communications.

Generate a SHORT, action-focused message (60-90 words max) for the specific stakeholder type. Use plain language. Lead with the action. No greetings, no signatures."""


def generate_cascade_message(
    stakeholder: str,
    province: str,
    pathogen: str,
    threshold_prob: float,
    model: str = DEFAULT_MODEL,
) -> tuple[str, bool]:
    """
    Generate a short, stakeholder-specific message for the response cascade.

    stakeholder: 'gp' | 'ed' | 'ngo' | 'public_health' | 'community'
    """
    pathogen_label = {
        "aedes_albopictus": "Aedes albopictus mosquito (carries dengue, chikungunya, Zika)",
        "culex_pipiens": "Culex pipiens mosquito (carries West Nile virus)",
        "ixodes_ricinus": "Ixodes ricinus tick (carries Lyme and TBE)",
        "anopheles_atroparvus": "Anopheles atroparvus mosquito (carries malaria)",
    }.get(pathogen, pathogen.replace("_", " "))

    api_key = _get_api_key()
    if not api_key:
        return _fallback_cascade_message(stakeholder, province, pathogen_label, threshold_prob), False

    try:
        import anthropic
    except ImportError:
        return _fallback_cascade_message(stakeholder, province, pathogen_label, threshold_prob), False

    persona_label = {
        "gp": "general practitioner",
        "ed": "emergency department clinician",
        "ngo": "field worker for an NGO",
        "public_health": "regional public health officer",
        "community": "general public (community SMS)",
    }.get(stakeholder, stakeholder)

    user_prompt = f"""Generate a brief alert message for a {persona_label} in {province}.

AcoustIQ has detected that climate suitability for {pathogen_label} in this province has crossed {threshold_prob:.0%}. Action threshold breached.

Tell them what to do NOW in 60-90 words. Be specific."""

    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model,
            max_tokens=200,
            system=CASCADE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return message.content[0].text, True
    except Exception as e:
        text = _fallback_cascade_message(stakeholder, province, pathogen_label, threshold_prob)
        text += f"\n\n_(API call failed — showing template.)_"
        return text, False


def _fallback_cascade_message(
    stakeholder: str,
    province: str,
    pathogen_label: str,
    threshold_prob: float,
) -> str:
    """Templated cascade messages when API is unavailable."""
    templates = {
        "gp": (
            f"**Action required.** AcoustIQ forecast: {pathogen_label} establishment "
            f"probability for {province} has crossed {threshold_prob:.0%}. From this week, "
            f"include this vector in your differential for any patient presenting with "
            f"compatible symptoms. Rapid diagnostic tests have been pre-positioned at your "
            f"regional laboratory. Refer suspected cases to regional surveillance."
        ),
        "ed": (
            f"**ED alert.** {province}: AcoustIQ has triggered a {threshold_prob:.0%} "
            f"threshold breach for {pathogen_label}. For fever-of-unknown-origin presentations, "
            f"add this vector to your differential. Order appropriate rapid tests immediately. "
            f"Pre-positioned RDT kits available at regional laboratory. Notify infection "
            f"prevention for compatible cases."
        ),
        "ngo": (
            f"**Field deployment trigger.** {province} has crossed the AcoustIQ threshold "
            f"({threshold_prob:.0%}) for {pathogen_label}. Coordinate larval-source clean-up "
            f"in high-density urban zones this week. Multilingual community materials and "
            f"sample kits available via the regional coordinator. Prioritise schools, markets, "
            f"and informal settlements."
        ),
        "public_health": (
            f"**Threshold breach.** {province}: {pathogen_label} climate suitability "
            f"{threshold_prob:.0%}. Initiate response protocol within 24 hours. "
            f"Pre-positioning logistics activated. Clinician briefings dispatched to GPs and EDs. "
            f"Community comms ready for translation review. Parametric finance trigger eligible. "
            f"Confirm activation via AcoustIQ dashboard."
        ),
        "community": (
            f"**Public health alert for {province}.** A type of mosquito that can carry "
            f"disease may become established in your area. Empty standing water around your "
            f"home this week — flower pots, buckets, gutters. Use insect repellent during "
            f"dawn and dusk. See your GP if you have unexplained fever. More info: localhealth.it/acoustiq"
        ),
    }
    return templates.get(stakeholder, "Action required — see AcoustIQ dashboard for details.")
