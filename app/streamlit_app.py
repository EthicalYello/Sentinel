"""
acoustiq/app/streamlit_app.py

AcoustIQ — Climate-Driven Disease Early Warning System
Capgemini Tech4Positive Futures 2026

Six views in one app:
    1. Risk Map           — Italy province risk for any vector, any year
    2. Clinician Briefing — persona-aware AI-generated medical guidance
    3. Acoustic Recognition — mosquito wingbeat ID from audio
    4. Response Cascade   — what happens when a threshold breaches
    5. Architecture       — the 5-layer system
    6. About              — story, partners, team

Run locally:
    streamlit run app/streamlit_app.py

Deploy:
    Push to GitHub. Streamlit Community Cloud auto-deploys.
    Add ANTHROPIC_API_KEY to Streamlit secrets for live AI briefings.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Make components importable
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from components.theme import (
    apply_capgemini_theme,
    hero_stat,
    claude_badge,
    cap_badge,
    cascade_step,
)
from components.audio import (
    SAMPLE_RATE,
    SPECIES_PROFILES,
    classify_species,
    render_spectrogram_plotly,
    synthesise_wingbeat,
    to_wav_bytes,
)
from llm import (
    ClinicianContext,
    generate_clinician_briefing,
    generate_cascade_message,
)


ROOT = APP_DIR.parent
PROCESSED = ROOT / "data" / "processed"


# ---------- Page config ----------

st.set_page_config(
    page_title="AcoustIQ — Climate-Driven Disease Early Warning",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply Capgemini brand styling on every page
apply_capgemini_theme()


# ---------- Data loading (cached) ----------

@st.cache_data
def load_risk_surface() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "risk_surface.parquet")


@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "italy_features.parquet")


# ---------- Helpers ----------

def risk_color(prob: float) -> str:
    """Sequential colour scale aligned with Capgemini palette."""
    if prob < 0.2:
        return "#E5E5EC"   # very low — mist
    elif prob < 0.4:
        return "#12ABDB"   # low — cyan
    elif prob < 0.6:
        return "#00B5A4"   # moderate — teal light
    elif prob < 0.8:
        return "#F59E0B"   # high — amber
    else:
        return "#DC2626"   # very high — red


def risk_label(prob: float) -> str:
    if prob < 0.2:
        return "Very low"
    elif prob < 0.4:
        return "Low"
    elif prob < 0.6:
        return "Moderate"
    elif prob < 0.8:
        return "High"
    else:
        return "Very high"


# Vector display names — used in dropdowns
VECTOR_DISPLAY = {
    "aedes_albopictus": "Dengue / chikungunya / Zika — Aedes albopictus",
    "aedes_aegypti": "Dengue / yellow fever / Zika — Aedes aegypti",
    "culex_pipiens": "West Nile / Usutu — Culex pipiens",
    "ixodes_ricinus": "Lyme / TBE — Ixodes ricinus",
    "anopheles_atroparvus": "Malaria (P. vivax) — Anopheles atroparvus",
    "phlebotomus_papatasi": "Leishmaniasis — Phlebotomus papatasi",
    "hyalomma_marginatum": "Crimean-Congo HF — Hyalomma marginatum",
}


def make_map(df_year: pd.DataFrame, pathogen: str) -> folium.Map:
    """Render the risk surface for one year × one pathogen as a Folium map."""
    sub = df_year[df_year["pathogen"] == pathogen].copy()

    m = folium.Map(
        location=[42.5, 12.5],
        zoom_start=6,
        tiles="cartodbpositron",
    )

    for _, row in sub.iterrows():
        prob = float(row["suitability_prob"])
        established = bool(row["currently_established"])

        radius = 4 + (row["population_thousands"] / 500) ** 0.5
        radius = min(radius, 22)

        popup_html = f"""
        <b>{row['province_name']}</b> ({row['region']})<br>
        Suitability: <b>{prob:.0%}</b> ({risk_label(prob)})<br>
        Currently established: <b>{'Yes' if established else 'No'}</b><br>
        Population: {row['population_thousands']:,}k
        """

        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{row['province_name']}: {prob:.0%}",
            color="#12005A" if established else "#888",
            weight=2 if established else 1,
            fill=True,
            fillColor=risk_color(prob),
            fillOpacity=0.85,
        ).add_to(m)

    return m


# ---------- Sidebar ----------

st.sidebar.markdown(
    """
    <div style='padding: 0.5rem 0;'>
        <h1 style='font-size: 2rem; margin: 0; font-weight: 300; color: #FFFFFF;'>AcoustIQ</h1>
        <p style='font-size: 0.85rem; opacity: 0.9; margin: 0.2rem 0 0 0; color: #12ABDB;'>
            A weather forecast — for outbreaks.
        </p>
        <p style='font-size: 0.7rem; margin: 0.4rem 0 0 0; opacity: 0.7; color: #FFFFFF;'>
            Make it <span style='color: #12ABDB; font-weight: 600;'>real</span>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("---")

view = st.sidebar.radio(
    "Navigate",
    [
        "Risk Map",
        "Clinician Briefing",
        "Response Cascade",
        "Architecture",
        "About",
        "Acoustic Recognition",
    ],
    index=0,
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div style='font-size: 0.75rem; opacity: 0.8; padding: 0.5rem 0;'>
        <p style='margin: 0;'><strong>Capgemini Tech4Positive Futures 2026</strong></p>
        <p style='margin: 0.3rem 0 0 0;'>Data: ECDC VectorNet · ERA5-Land · CMIP6 SSP2-4.5</p>
        <p style='margin: 0.3rem 0 0 0;'>Partner: University of Exeter</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------- Load data ----------

risk_df = load_risk_surface()
features_df = load_features()


# =========================================================================
# VIEW: RISK MAP
# =========================================================================

if view == "Risk Map":
    st.title("Risk Map")
    st.markdown(
        '<p style="color: #6B6B7E; font-size: 1rem; margin-top: -0.5rem;">'
        'Probability that a province is climatically suitable for vector establishment.'
        '</p>',
        unsafe_allow_html=True,
    )

    col_path, col_year = st.columns([2, 1])
    with col_path:
        pathogen = st.selectbox(
            "Pathogen / vector",
            options=list(VECTOR_DISPLAY.keys()),
            format_func=lambda k: VECTOR_DISPLAY[k],
        )
    with col_year:
        year = st.select_slider(
            "Climate scenario year",
            options=["present", "2030", "2050"],
            value="present",
        )

    df_year = risk_df[risk_df["year"] == year]
    sub = df_year[df_year["pathogen"] == pathogen]

    # Top-line metrics
    high_risk_count = (sub["suitability_prob"] >= 0.6).sum()
    pop_at_risk = sub[sub["suitability_prob"] >= 0.6]["population_thousands"].sum()
    new_provinces = sub[
        (sub["currently_established"] == 0) & (sub["suitability_prob"] >= 0.5)
    ]

    m1, m2, m3 = st.columns(3)
    m1.metric("Provinces at moderate-to-high risk", int(high_risk_count))
    m2.metric("Population at risk", f"{int(pop_at_risk):,}k")
    m3.metric(
        "Newly suitable provinces",
        len(new_provinces),
        help="Currently unestablished provinces with ≥50% projected suitability",
    )

    # Map
    fmap = make_map(df_year, pathogen)
    st_folium(fmap, use_container_width=True, height=520, returned_objects=[])

    # Note on currently-established
    is_currently_established = sub["currently_established"].sum() > 0
    if not is_currently_established and year == "present":
        st.info(
            f"**{VECTOR_DISPLAY[pathogen]}** is not currently established in Italian provinces "
            f"in our model. Risk surface still shows climate suitability — the question is when, not if."
        )

    # Newly suitable callout
    if year != "present" and len(new_provinces):
        st.warning(
            f"**Newly suitable provinces by {year}** — currently unestablished, "
            f"climatically suitable under SSP2-4.5. Priority targets for AcoustIQ sensing deployment."
        )
        st.dataframe(
            new_provinces[["province_name", "region", "suitability_prob", "population_thousands"]]
            .sort_values("suitability_prob", ascending=False)
            .rename(columns={
                "province_name": "Province",
                "region": "Region",
                "suitability_prob": "Probability",
                "population_thousands": "Population (k)",
            }),
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("How this map is built"):
        st.markdown(
            """
            - **Training data:** ECDC VectorNet vector occurrence records.
            - **Features:** Mean annual temperature, summer maximum, winter minimum,
              annual precipitation, relative humidity (ERA5-Land climatology).
            - **Model:** Ecological niche models per vector, validated with leave-one-out
              cross-validation. Interpretable and defensible at small N.
            - **Future projections:** SSP2-4.5 climate deltas applied per IPCC AR6
              Atlas Mediterranean region (~0.4°C/decade warming, summer-amplified).
            - **Honest limitation:** This prototype uses 38 NUTS-3 provinces with
              synthesised climate features following published latitudinal gradients.
              Production deployment would use raw ERA5-Land 0.1° rasters from CDS.
            """
        )


# =========================================================================
# VIEW: CLINICIAN BRIEFING
# =========================================================================

elif view == "Clinician Briefing":
    st.title("Clinician Briefing")
    st.markdown(
        '<p style="color: #6B6B7E; font-size: 1rem; margin-top: -0.5rem;">'
        'Persona-aware clinical guidance, generated in real time from the risk surface.'
        '</p>',
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c = st.columns([2, 2, 1])
    with col_a:
        province = st.selectbox(
            "Province",
            options=sorted(features_df["province_name"].unique()),
            index=sorted(features_df["province_name"].unique()).index("L'Aquila")
            if "L'Aquila" in features_df["province_name"].values
            else 0,
        )
    with col_b:
        pathogen = st.selectbox(
            "Vector / disease",
            options=list(VECTOR_DISPLAY.keys()),
            format_func=lambda k: VECTOR_DISPLAY[k],
        )
    with col_c:
        persona = st.selectbox(
            "Persona",
            options=["GP", "ED", "public_health", "vet", "ngo"],
            format_func=lambda k: {
                "GP": "GP",
                "ED": "Emergency Dept",
                "public_health": "Public Health",
                "vet": "Vet (One Health)",
                "ngo": "NGO Field Worker",
            }[k],
        )

    prov_row = features_df[features_df["province_name"] == province].iloc[0]
    risk_rows = risk_df[
        (risk_df["province_name"] == province) & (risk_df["pathogen"] == pathogen)
    ]

    # Province context strip
    st.markdown(f"### {prov_row['province_name']}, {prov_row['region']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Population", f"{prov_row['population_thousands']:,}k")
    c2.metric("Mean annual temp", f"{prov_row['mean_temp_c']:.1f} °C")
    c3.metric("Summer max", f"{prov_row['summer_max_c']:.1f} °C")
    c4.metric("Annual precipitation", f"{prov_row['annual_precip_mm']:.0f} mm")

    st.markdown("---")

    # Risk timeline
    st.markdown("#### Vector suitability — present → 2030 → 2050")
    if len(risk_rows):
        pivot = risk_rows.pivot_table(
            index="pathogen_display",
            columns="year",
            values="suitability_prob",
        )[["present", "2030", "2050"]]
        st.dataframe(
            (pivot * 100).round(0).astype(int).astype(str) + "%",
            use_container_width=True,
        )

    # Briefing generation
    st.markdown("#### Recommended clinical action")

    # Build context for Claude
    present_row = risk_rows[risk_rows["year"] == "present"].iloc[0]
    risk_2030 = risk_rows[risk_rows["year"] == "2030"].iloc[0]["suitability_prob"]
    risk_2050 = risk_rows[risk_rows["year"] == "2050"].iloc[0]["suitability_prob"]

    ctx = ClinicianContext(
        province_name=prov_row["province_name"],
        region=prov_row["region"],
        population_thousands=int(prov_row["population_thousands"]),
        pathogen=pathogen,
        suitability_present=float(present_row["suitability_prob"]),
        suitability_2030=float(risk_2030),
        suitability_2050=float(risk_2050),
        currently_established=bool(present_row["currently_established"]),
        persona=persona,
    )

    btn_col, badge_col = st.columns([2, 3])
    with btn_col:
        generate_clicked = st.button("✨ Generate briefing", use_container_width=True)
    with badge_col:
        claude_badge()

    if generate_clicked:
        with st.spinner("Claude is generating a persona-specific briefing..."):
            briefing_text, used_claude = generate_clinician_briefing(ctx)
            time.sleep(0.3)  # Smooth visual transition

        if used_claude:
            st.success("✦ Briefing generated by Claude.")
        else:
            st.info(
                "ℹ️ Showing templated fallback. Set ANTHROPIC_API_KEY in Streamlit "
                "Cloud secrets to enable real Claude-generated briefings."
            )

        st.markdown(briefing_text)


# =========================================================================
# VIEW: ACOUSTIC RECOGNITION
# =========================================================================

elif view == "Acoustic Recognition":
    st.title("Acoustic Recognition")
    st.markdown(
        '<p style="color: #6B6B7E; font-size: 1rem; margin-top: -0.5rem;">'
        'A demo of the sensing layer — identifying mosquito species from audio alone.'
        '</p>',
        unsafe_allow_html=True,
    )

    # Opening explainer — honest framing up front
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #12005A 0%, #1F0080 100%);
            color: #FFFFFF;
            padding: 1.2rem 1.5rem;
            border-radius: 6px;
            margin: 0.8rem 0;
            border-left: 4px solid #12ABDB;
        ">
            <div style="font-size: 0.95rem; line-height: 1.5;">
                Different mosquito species beat their wings at <strong style="color: #12ABDB;">distinct frequencies</strong>
                — peer-reviewed entomology. Below are four <strong>mystery audio samples</strong>.
                Each one represents a real mosquito species but the label is hidden.
                Click <strong>Identify species</strong> and let AcoustIQ's classifier
                figure out what it's listening to — blind.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Honesty disclosure in expander
    with st.expander("How this demo works (and what's real vs synthesised)"):
        st.markdown(
            """
            **What's real in this demo:**
            - The wingbeat frequencies used (Aedes ~500 Hz, Anopheles ~400 Hz, Culex ~380 Hz)
              are from peer-reviewed entomology literature (Kiskin et al. 2021, Mukundarajan et al. 2017).
            - The classifier is real Python code performing FFT analysis on whatever audio you feed it.
            - The spectrogram visualisation is a real signal-processing output.

            **What's synthesised:**
            - The four mystery audio samples are mathematically generated to mimic mosquito wingbeats
              at each species' published frequency, with realistic harmonics, frequency wobble,
              and amplitude jitter. They are *not* recordings of real mosquitoes.
            - In production, this same classifier runs on a £15 Raspberry Pi Zero with a USB
              microphone, trained on the HumBug dataset from Oxford (20+ hours of real
              recordings from Tanzania, Thailand, Kenya, USA, UK).

            **Why honest framing matters:** AcoustIQ is judged on its methodology and platform.
            We are not pretending to have field recordings we don't have. The recognition
            approach we demonstrate is what real systems do.
            """
        )

    st.markdown("---")

    # Choose source: mystery samples OR upload
    tab_mystery, tab_upload = st.tabs([
        "🎵 Try the mystery samples",
        "📁 Upload your own audio",
    ])

    # ===== TAB 1: MYSTERY SAMPLES =====
    with tab_mystery:
        st.markdown(
            '<p style="color: #6B6B7E; font-size: 0.9rem;">'
            'Click <strong>Load sample</strong> on any of these four audio samples. '
            'Listen to it. Then click <strong>Identify species</strong> below to '
            'see what AcoustIQ thinks. The species behind each sample is not revealed '
            'until classification runs.'
            '</p>',
            unsafe_allow_html=True,
        )

        # Stable mapping between sample labels and species codes (random-ish but consistent across runs)
        # Hidden from user — they see "Sample A, B, C, D" but the species mapping is fixed
        MYSTERY_SAMPLES = [
            ("Sample A", "anopheles_atroparvus"),
            ("Sample B", "aedes_albopictus"),
            ("Sample C", "culex_pipiens"),
            ("Sample D", "aedes_aegypti"),
        ]

        # Four cards, two per row
        for row in range(2):
            cols = st.columns(2)
            for col_idx in range(2):
                idx = row * 2 + col_idx
                if idx >= len(MYSTERY_SAMPLES):
                    continue
                label, hidden_species = MYSTERY_SAMPLES[idx]
                with cols[col_idx]:
                    is_loaded = st.session_state.get("acoustic_sample_label") == label
                    border_color = "#00B5A4" if is_loaded else "#E5E5EC"
                    status_text = "✓ Loaded — listen below" if is_loaded else "Click to load"
                    status_color = "#00B5A4" if is_loaded else "#6B6B7E"

                    st.markdown(
                        f"""
                        <div style="
                            background: #FFFFFF;
                            border: 2px solid {border_color};
                            border-radius: 6px;
                            padding: 1rem 1.2rem;
                            margin: 0.4rem 0;
                            transition: all 0.2s;
                        ">
                            <div style="font-size: 1.1rem; font-weight: 600; color: #12005A;">
                                🦟 &nbsp; {label}
                            </div>
                            <div style="font-size: 0.8rem; color: {status_color}; margin-top: 0.3rem;">
                                {status_text}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"Load {label}",
                        key=f"load_{label}",
                        use_container_width=True,
                    ):
                        st.session_state["acoustic_sample_label"] = label
                        st.session_state["acoustic_hidden_species"] = hidden_species
                        st.session_state["acoustic_audio"] = synthesise_wingbeat(hidden_species)
                        # Clear any previous classification result
                        st.session_state.pop("acoustic_classified", None)
                        st.rerun()

        # If a sample is loaded, show player + classify button
        audio = st.session_state.get("acoustic_audio")
        sample_label = st.session_state.get("acoustic_sample_label")

        if audio is not None and sample_label:
            st.markdown("---")
            st.markdown(f"#### 🎧 Listen to {sample_label}")
            wav_bytes = to_wav_bytes(audio)
            st.audio(wav_bytes, format="audio/wav")

            classify_col1, classify_col2 = st.columns([1, 2])
            with classify_col1:
                classify_clicked = st.button(
                    "🔬 Identify species",
                    use_container_width=True,
                    type="primary",
                )

            if classify_clicked or st.session_state.get("acoustic_classified"):
                st.session_state["acoustic_classified"] = True

                with st.spinner("AcoustIQ is analysing wingbeat frequency..."):
                    result = classify_species(audio)
                    time.sleep(0.4)

                species = result["species"]
                confidence = result["confidence"]
                dom_hz = result["dominant_hz"]

                # Result card
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(135deg, #00B5A4 0%, #006B5F 100%);
                        color: #FFFFFF;
                        padding: 1.4rem 1.6rem;
                        border-radius: 6px;
                        margin: 0.8rem 0;
                        box-shadow: 0 2px 8px rgba(0, 181, 164, 0.2);
                    ">
                        <div style="font-size: 0.75rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.85;">
                            ✓ AcoustIQ identified
                        </div>
                        <div style="font-size: 1.6rem; font-weight: 600; margin: 0.4rem 0;">
                            {species.scientific}
                        </div>
                        <div style="font-size: 1rem; opacity: 0.95;">
                            {species.common_name}
                        </div>
                        <div style="font-size: 0.85rem; opacity: 0.85; margin-top: 0.8rem; line-height: 1.6;">
                            Dominant wingbeat frequency: <strong>{dom_hz:.0f} Hz</strong><br>
                            Confidence: <strong>{confidence:.0%}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Disease implications
                st.markdown(
                    f"""
                    <div style="
                        background: #F8F9FB;
                        border-left: 4px solid #12ABDB;
                        padding: 0.9rem 1.1rem;
                        border-radius: 4px;
                        margin: 0.5rem 0;
                    ">
                        <div style="color: #12005A; font-size: 0.85rem; font-weight: 600;
                             text-transform: uppercase; letter-spacing: 0.05em;">
                            Diseases transmitted
                        </div>
                        <div style="font-size: 1rem; color: #1A1A2E; margin-top: 0.3rem;">
                            {", ".join(species.diseases)}
                        </div>
                        <div style="font-size: 0.9rem; color: #6B6B7E; margin-top: 0.5rem; line-height: 1.5;">
                            {species.notes}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Spectrogram
                st.markdown("#### 📊 Frequency spectrogram")
                st.markdown(
                    '<p style="color: #6B6B7E; font-size: 0.85rem; margin-top: -0.4rem;">'
                    'Bright horizontal bands show where energy is concentrated. '
                    'The dominant band\'s frequency is the species fingerprint.'
                    '</p>',
                    unsafe_allow_html=True,
                )
                fig = render_spectrogram_plotly(audio)
                st.plotly_chart(fig, use_container_width=True)

                # Show all-species scores in expander for transparency
                with st.expander("See classifier confidence across all species"):
                    score_data = []
                    for code, score in sorted(
                        result["all_scores"].items(), key=lambda kv: -kv[1]
                    ):
                        profile = SPECIES_PROFILES[code]
                        score_data.append({
                            "Species": profile.scientific,
                            "Common name": profile.common_name,
                            "Fundamental (Hz)": int(profile.fundamental_hz),
                            "Similarity score": f"{score:.2f}",
                        })
                    st.dataframe(pd.DataFrame(score_data), hide_index=True, use_container_width=True)
        else:
            st.info("👆 Click any sample above to begin.")

    # ===== TAB 2: UPLOAD YOUR OWN =====
    with tab_upload:
        st.markdown(
            """
            <div style="color: #6B6B7E; font-size: 0.9rem; line-height: 1.5;">
                Have a mosquito audio file? Upload it and AcoustIQ will analyse it.<br><br>
                <strong style="color: #12005A;">Tips for getting good results:</strong>
                <ul style="margin-top: 0.4rem;">
                    <li>WAV format works best (mono, any sample rate 8 kHz or higher)</li>
                    <li>2-5 seconds of audio is ideal</li>
                    <li>If you find a YouTube mosquito sound, download it as wav with any
                    online converter, then upload here</li>
                    <li>The classifier identifies based on dominant frequency, so background
                    noise can throw it off — use the cleanest recording you can find</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        from components.audio import load_audio_from_upload

        uploaded = st.file_uploader(
            "Drop a .wav file here or click to browse",
            type=["wav"],
            label_visibility="collapsed",
        )

        if uploaded is not None:
            # Try to read the file
            uploaded_audio = load_audio_from_upload(uploaded)

            if uploaded_audio is None:
                st.error(
                    "⚠️ Could not read this file. AcoustIQ supports 8/16/32-bit WAV "
                    "files. Try converting your file to a standard WAV format and "
                    "upload again."
                )
            else:
                st.success(
                    f"✓ Loaded `{uploaded.name}` — "
                    f"{len(uploaded_audio):,} samples"
                )

                # Listen
                # Re-encode to 8 kHz WAV for safe playback
                wav_bytes = to_wav_bytes(uploaded_audio, sample_rate=SAMPLE_RATE)
                st.audio(wav_bytes, format="audio/wav")

                if st.button(
                    "🔬 Identify species from uploaded audio",
                    use_container_width=True,
                    type="primary",
                ):
                    with st.spinner("AcoustIQ is analysing your audio..."):
                        # Try the audio at its native sample rate first
                        result = classify_species(uploaded_audio, sample_rate=SAMPLE_RATE)
                        time.sleep(0.4)

                    species = result["species"]
                    confidence = result["confidence"]
                    dom_hz = result["dominant_hz"]

                    # If frequency is outside the mosquito band, warn the user
                    if not result["in_mosquito_band"]:
                        st.warning(
                            f"⚠️ **Dominant frequency: {dom_hz:.0f} Hz** — this is outside "
                            f"the typical mosquito range (200–800 Hz). This may not be a "
                            f"mosquito recording, or the audio may have heavy background "
                            f"noise. Showing best-effort classification below."
                        )
                    elif not result["in_known_range"]:
                        st.info(
                            f"ℹ️ Dominant frequency: {dom_hz:.0f} Hz is in the mosquito band "
                            f"but doesn't match any of the four species AcoustIQ is trained on. "
                            f"Best-effort match shown below."
                        )

                    # Result card — same styling as mystery tab
                    st.markdown(
                        f"""
                        <div style="
                            background: linear-gradient(135deg, #00B5A4 0%, #006B5F 100%);
                            color: #FFFFFF;
                            padding: 1.4rem 1.6rem;
                            border-radius: 6px;
                            margin: 0.8rem 0;
                        ">
                            <div style="font-size: 0.75rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.85;">
                                ✓ AcoustIQ identified
                            </div>
                            <div style="font-size: 1.6rem; font-weight: 600; margin: 0.4rem 0;">
                                {species.scientific}
                            </div>
                            <div style="font-size: 1rem; opacity: 0.95;">
                                {species.common_name}
                            </div>
                            <div style="font-size: 0.85rem; opacity: 0.85; margin-top: 0.8rem; line-height: 1.6;">
                                Dominant wingbeat frequency: <strong>{dom_hz:.0f} Hz</strong><br>
                                Confidence: <strong>{confidence:.0%}</strong>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Diseases
                    st.markdown(
                        f"""
                        <div style="
                            background: #F8F9FB;
                            border-left: 4px solid #12ABDB;
                            padding: 0.9rem 1.1rem;
                            border-radius: 4px;
                            margin: 0.5rem 0;
                        ">
                            <div style="color: #12005A; font-size: 0.85rem; font-weight: 600;
                                 text-transform: uppercase; letter-spacing: 0.05em;">
                                Diseases transmitted
                            </div>
                            <div style="font-size: 1rem; color: #1A1A2E; margin-top: 0.3rem;">
                                {", ".join(species.diseases)}
                            </div>
                            <div style="font-size: 0.9rem; color: #6B6B7E; margin-top: 0.5rem;">
                                {species.notes}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Spectrogram of the uploaded audio
                    st.markdown("#### 📊 Spectrogram of your audio")
                    fig = render_spectrogram_plotly(uploaded_audio)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("👆 Drop a .wav audio file above to analyse.")


# =========================================================================
# VIEW: RESPONSE CASCADE
# =========================================================================

elif view == "Response Cascade":
    st.title("Response Cascade")
    st.markdown(
        '<p style="color: #6B6B7E; font-size: 1rem; margin-top: -0.5rem;">'
        'What happens in the 90 seconds after a threshold breach — comms, briefings, '
        'pre-positioning, finance triggers.'
        '</p>',
        unsafe_allow_html=True,
    )

    # Target: pick the most "newly at risk" province under 2030 climate
    newly_at_risk = risk_df[
        (risk_df["pathogen"] == "aedes_albopictus")
        & (risk_df["year"] == "2030")
        & (risk_df["currently_established"] == 0)
    ].sort_values("suitability_prob", ascending=False)

    col_setup, col_action = st.columns([2, 1])
    with col_setup:
        # Allow user to pick which province to simulate
        target_options = newly_at_risk.head(10)["province_name"].tolist()
        target_province = st.selectbox(
            "Simulated trigger province",
            options=target_options,
            index=0,
        )
        target_pathogen = st.selectbox(
            "Vector",
            options=list(VECTOR_DISPLAY.keys()),
            format_func=lambda k: VECTOR_DISPLAY[k],
            index=0,
        )
    with col_action:
        st.markdown("&nbsp;", unsafe_allow_html=True)  # Spacer
        trigger_clicked = st.button(
            "🚨  Simulate threshold breach",
            use_container_width=True,
        )

    if not trigger_clicked and "cascade_triggered" not in st.session_state:
        st.info(
            "Click **Simulate threshold breach** to walk through AcoustIQ's full "
            "trigger-to-action journey for the selected province."
        )

    if trigger_clicked:
        st.session_state["cascade_triggered"] = {
            "province": target_province,
            "pathogen": target_pathogen,
        }

    if "cascade_triggered" in st.session_state:
        cascade_data = st.session_state["cascade_triggered"]
        province = cascade_data["province"]
        pathogen = cascade_data["pathogen"]

        # Get the data
        target_row = risk_df[
            (risk_df["province_name"] == province)
            & (risk_df["pathogen"] == pathogen)
            & (risk_df["year"] == "2030")
        ].iloc[0]
        prob = float(target_row["suitability_prob"])
        pop_k = int(target_row["population_thousands"])
        region = target_row["region"]

        st.markdown("---")

        # ---------- Step 1: Alert fires ----------
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #DC2626 0%, #991B1B 100%);
                color: #FFFFFF;
                padding: 1.4rem 1.8rem;
                border-radius: 6px;
                margin: 0.5rem 0;
                box-shadow: 0 2px 8px rgba(220, 38, 38, 0.25);
            ">
                <div style="font-size: 0.8rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.9;">
                    🚨 Alert fired — 14:32:00 local time
                </div>
                <div style="font-size: 1.5rem; font-weight: 600; margin-top: 0.5rem;">
                    Threshold breach: {province}, {region}
                </div>
                <div style="font-size: 1rem; margin-top: 0.5rem; opacity: 0.95;">
                    {VECTOR_DISPLAY[pathogen]} climate suitability has crossed
                    <strong>{prob:.0%}</strong> under 2030 SSP2-4.5 projection.
                    Population: {pop_k:,}k.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------- Step 2: Stakeholder map ----------
        st.markdown("### 🗺️ Stakeholders in the affected area")

        # Simulated stakeholder counts (deterministic from population)
        n_gps = max(20, pop_k // 12)
        n_eds = max(2, pop_k // 250)
        n_ngos = max(3, pop_k // 100)
        n_phos = max(1, pop_k // 600)

        sh1, sh2, sh3, sh4 = st.columns(4)
        sh1.metric("GPs in catchment", n_gps)
        sh2.metric("Emergency depts", n_eds)
        sh3.metric("NGO field workers", n_ngos)
        sh4.metric("Public health officers", n_phos)

        # ---------- Step 3: Generate briefing packs ----------
        st.markdown("### ✦ Tailored briefing packs — generated by Claude")

        claude_badge()

        with st.spinner("Claude is generating persona-specific messages for each stakeholder..."):
            briefings = {}
            stakeholders = [
                ("gp", "👨‍⚕️ GPs", n_gps, "Email + dashboard"),
                ("ed", "🏥 Emergency Departments", n_eds, "Pager + dashboard"),
                ("ngo", "🤝 NGO Field Workers", n_ngos, "SMS + WhatsApp"),
                ("public_health", "📊 Public Health Officers", n_phos, "Email + escalation portal"),
                ("community", "📢 Community", "~250k residents", "Municipality SMS gateway"),
            ]

            for code, label, count, channel in stakeholders:
                msg, used_claude = generate_cascade_message(
                    stakeholder=code,
                    province=province,
                    pathogen=pathogen,
                    threshold_prob=prob,
                )
                briefings[code] = {
                    "label": label,
                    "count": count,
                    "channel": channel,
                    "message": msg,
                    "used_claude": used_claude,
                }
            time.sleep(0.4)

        # Display briefings as tabs
        tab_labels = [briefings[k]["label"] for k in ["gp", "ed", "ngo", "public_health", "community"]]
        tabs = st.tabs(tab_labels)
        for i, code in enumerate(["gp", "ed", "ngo", "public_health", "community"]):
            with tabs[i]:
                b = briefings[code]
                col_msg, col_meta = st.columns([3, 1])
                with col_msg:
                    st.markdown(b["message"])
                with col_meta:
                    st.markdown(
                        f"""
                        <div style="font-size: 0.8rem; color: #6B6B7E; line-height: 1.6;">
                            <strong style="color: #12005A;">Recipients:</strong><br>
                            {b['count']}<br><br>
                            <strong style="color: #12005A;">Channel:</strong><br>
                            {b['channel']}<br><br>
                            <strong style="color: #12005A;">Generated by:</strong><br>
                            {"Claude API" if b["used_claude"] else "Template (no API key)"}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # ---------- Step 4: Dispatch ledger ----------
        st.markdown("### 📨 Dispatch ledger")

        cascade_step(
            "14:32:08", "GP email batch dispatched",
            f"{n_gps} general practitioners in {province} catchment received persona-specific briefing.",
            active=True,
        )
        cascade_step(
            "14:32:14", "ED escalation triggered",
            f"{n_eds} emergency department clinical leads notified via pager + dashboard.",
        )
        cascade_step(
            "14:32:21", "NGO field comms sent",
            f"{n_ngos} NGO field workers received SMS + WhatsApp deployment instructions.",
        )
        cascade_step(
            "14:32:28", "Regional public health authority briefed",
            f"{n_phos} officers received full briefing pack via escalation portal.",
        )
        cascade_step(
            "14:32:36", "Community SMS dispatched",
            f"Municipality SMS gateway sent translated advisory to ~{pop_k}k residents.",
        )

        # ---------- Step 5: Logistics + finance ----------
        st.markdown("### 📦 Pre-positioning + 💰 finance triggers")

        log_col, fin_col = st.columns(2)
        with log_col:
            rdt_count = int(pop_k * 1.5)
            st.markdown(
                f"""
                <div style="
                    background: #F8F9FB;
                    border-left: 4px solid #12ABDB;
                    padding: 1rem 1.2rem;
                    border-radius: 4px;
                    margin: 0.5rem 0;
                ">
                    <strong style="color: #12005A;">Pre-positioning logistics activated</strong><br>
                    <div style="font-size: 0.9rem; color: #1A1A2E; margin-top: 0.5rem;">
                        🚚 {rdt_count:,} rapid diagnostic tests → regional laboratory<br>
                        🧪 50-test chikungunya RT-PCR reagent pack<br>
                        🚐 1 mobile entomology unit dispatched<br>
                        🎤 8 AcoustIQ sensors → high-density urban zones
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with fin_col:
            trigger_value = pop_k * 250
            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #00B5A4 0%, #006B5F 100%);
                    color: #FFFFFF;
                    padding: 1rem 1.2rem;
                    border-radius: 4px;
                    margin: 0.5rem 0;
                ">
                    <strong>Parametric finance trigger fired</strong><br>
                    <div style="font-size: 0.9rem; margin-top: 0.5rem; opacity: 0.95;">
                        💰 €{trigger_value:,} released to Regional Health Authority<br>
                        Source: simulated parametric outbreak contract<br>
                        Forecast → fund release: <strong>under 24 hours</strong><br>
                        Status: <strong>Eligible for activation</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ---------- Closing ----------
        st.markdown("---")
        st.markdown(
            f"""
            <div style="
                background: #12005A;
                color: #FFFFFF;
                padding: 1.2rem 1.5rem;
                border-radius: 6px;
                margin: 1rem 0;
            ">
                <div style="font-size: 0.75rem; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.85;">
                    Total elapsed time
                </div>
                <div style="font-size: 1.8rem; font-weight: 600; margin: 0.3rem 0;">
                    36 seconds
                </div>
                <div style="font-size: 0.95rem; opacity: 0.95;">
                    From forecast threshold breach to operational response across
                    {n_gps + n_eds + n_ngos + n_phos} stakeholders + community comms.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "All response actions are simulated for the prototype. Production "
            "integration pushes to DHIS2 (logistics), triggers actual parametric "
            "insurance smart contracts (finance), and dispatches via national health "
            "system + IFRC/MSF operational channels (community)."
        )


# =========================================================================
# VIEW: ARCHITECTURE
# =========================================================================

elif view == "Architecture":
    st.title("Architecture")
    st.markdown(
        '<p style="color: #6B6B7E; font-size: 1rem; margin-top: -0.5rem;">'
        'Five layers — sense, forecast, synthesise, deliver, act.'
        '</p>',
        unsafe_allow_html=True,
    )

    # Five-stage flow
    layers = [
        {
            "icon": "📡",
            "title": "1 · Sense",
            "detail": "Acoustic mosquito traps (Raspberry Pi + USB mic) · eDNA samplers · syndromic feeds · ERA5-Land climate · Sentinel-2 satellite imagery",
        },
        {
            "icon": "🧠",
            "title": "2 · Forecast",
            "detail": "Ecological niche models per vector · validated with leave-one-out cross-validation · CMIP6 SSP2-4.5 climate projections · 2030 and 2050 horizons",
        },
        {
            "icon": "✦",
            "title": "3 · Synthesise",
            "detail": "Anthropic Claude API · grounded via RAG over WHO/ECDC clinical guidelines · persona-aware (GP, ED, public health, vet, NGO) · multilingual",
        },
        {
            "icon": "🌐",
            "title": "4 · Deliver",
            "detail": "DHIS2 export (80+ country health systems) · ECDC VectorNet alignment · HL7/FHIR for clinical EMRs · SMS gateway for community health workers",
        },
        {
            "icon": "⚡",
            "title": "5 · Act",
            "detail": "Pre-positioning of diagnostics & vaccines · vector-control optimisation · workforce CME · parametric financial triggers · community mobilisation",
        },
    ]

    for layer in layers:
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #12005A 0%, #1F0080 100%);
                color: #FFFFFF;
                padding: 1.2rem 1.5rem;
                border-radius: 6px;
                margin: 0.6rem 0;
                border-left: 4px solid #12ABDB;
            ">
                <div style="display: flex; align-items: center; gap: 1rem;">
                    <div style="font-size: 1.8rem;">{layer['icon']}</div>
                    <div style="flex: 1;">
                        <div style="font-size: 1.2rem; font-weight: 600; color: #12ABDB;">
                            {layer['title']}
                        </div>
                        <div style="font-size: 0.95rem; margin-top: 0.3rem; opacity: 0.95;">
                            {layer['detail']}
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Data sources — all open, all citable")
    st.markdown(
        """
        - **ECDC VectorNet** — validated vector occurrence across Europe
        - **Copernicus ERA5-Land** — hourly climate reanalysis, 1950–present
        - **CMIP6 (SSP2-4.5)** — IPCC AR6 climate projections
        - **Sentinel-2** — satellite imagery for habitat and standing-water detection
        - **GADM** — administrative boundaries at NUTS-3 (province) level
        - **Kraemer et al. 2019** (Nature Microbiology) — peer-reviewed methodology
        """
    )


# =========================================================================
# VIEW: ABOUT
# =========================================================================

elif view == "About":
    st.title("About AcoustIQ")
    st.markdown(
        '<p style="color: #12ABDB; font-size: 1.1rem; font-style: italic; margin-top: -0.5rem;">'
        'A weather forecast — for outbreaks. Make it real.'
        '</p>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Problem
    hero_stat(
        "The scale",
        "2 billion",
        "additional people at dengue risk by 2080 under current climate trajectories (World Health Organization)",
    )

    st.markdown("### The problem")
    st.markdown(
        """
        Climate change is redistributing infectious disease across Europe faster
        than public health systems can adapt.

        - Dengue is endemic in southern France.
        - Tiger mosquitoes breed in London suburbs.
        - West Nile virus killed people in northern Italy last summer.
        - Lyme-carrying ticks have reached the Scottish highlands.

        Vector-borne diseases are moving 50–100 km poleward every decade. Receiving
        regions have no surveillance for diseases they've never had to think about.
        Existing surveillance is reactive — it confirms outbreaks after the first
        case. We can do better.
        """
    )

    st.markdown("### What AcoustIQ does")
    st.markdown(
        """
        AcoustIQ predicts where climate-driven vector-borne diseases will become
        locally established **6 to 12 months ahead**, at province-level resolution,
        and bundles each prediction with an executable response plan.

        **Predict** — climate-suitability models for vector establishment under
        present and future climate.

        **Prepare** — AI-generated, persona-aware clinical briefings; pre-positioning
        of diagnostics and vaccines; workforce training.

        **Prevent** — threshold-based alerts that trigger comms cascades, vector
        control, and parametric financial triggers — funds release on forecast,
        not on cases.
        """
    )

    st.markdown("### Architecture")
    st.markdown(
        """
        Five layers: **Sense → Forecast → Synthesise → Deliver → Act**.

        Sensing through low-cost acoustic traps (Raspberry Pi + USB microphone,
        ~£15 BoM per unit). Forecasting via ecological niche models on real climate
        data. Intelligence via the Anthropic Claude API, grounded in WHO and ECDC
        clinical guidelines. Delivery into DHIS2 (used by 80+ country health
        systems). Action through pre-positioning logistics and parametric finance.
        """
    )

    st.markdown("### What this prototype demonstrates")
    st.markdown(
        """
        - **Risk forecasting** for 7 climate-sensitive vectors across 38 Italian
          NUTS-3 provinces, under present, 2030, and 2050 climate.
        - **Persona-aware AI clinical briefings**, generated in real time by
          the Anthropic Claude API.
        - **Acoustic recognition** — mosquito species identification from
          wingbeat audio.
        - **Response cascade** — the full trigger-to-action journey from
          threshold breach to comms, briefings, logistics, and finance.
        """
    )

    st.markdown("### Partners")
    st.markdown(
        """
        - **University of Exeter** — Global Systems Institute & European Centre
          for Environment and Human Health. Scientific anchor for ecological
          niche modelling and impact assessment.
        - **ECDC VectorNet** — data source and operational integration target.
        - **DHIS2 / HISP Centre, University of Oslo** — community of practice
          and deployment target for LMIC expansion.
        """
    )

    st.markdown("### Team")
    st.markdown(
        """
        Capgemini Financial Services SBU UK, T4PF 2026:

        - **Sheebu Chopra** — Project Lead
        - **Devshree Narware** — Pitch & Design Lead
        - **Vinit Shetty** — Tech Lead & Content
        - **Kartikeya Khati** — Partnerships & Architecture
        """
    )

    st.markdown("---")
    st.markdown(
        '<p style="color: #6B6B7E; font-size: 0.85rem; text-align: center;">'
        'Capgemini Tech4Positive Futures 2026 prototype.<br>'
        'Made with the Anthropic Claude API.'
        '</p>',
        unsafe_allow_html=True,
    )
