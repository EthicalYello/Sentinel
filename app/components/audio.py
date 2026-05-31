"""
acoustiq/app/components/audio.py

Mosquito wingbeat audio synthesis and spectrogram analysis.

This module:
1. Synthesises wingbeat audio at species-characteristic frequencies
2. Generates a spectrogram from any audio input
3. Classifies species based on dominant frequency (rule-based for demo)

Science basis:
    Real mosquito wingbeat frequencies (from peer-reviewed entomology):
    - Aedes albopictus:  ~450-600 Hz (fundamental ~500 Hz)
    - Aedes aegypti:     ~400-700 Hz (fundamental ~500 Hz)
    - Anopheles spp.:    ~300-500 Hz (fundamental ~400 Hz)
    - Culex pipiens:     ~350-450 Hz (fundamental ~380 Hz)

References:
    - Mukundarajan et al. 2017 (eLife)
    - Kiskin et al. 2021 (HumBug project, Oxford)

The synthesised audio here is NOT a recording of real mosquitoes — it is
mathematically generated audio at the characteristic frequencies these
species emit, demonstrating the classification approach. In production,
this module is replaced by a TFLite classifier trained on real recordings.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from typing import Optional

import numpy as np


# Sample rate for synthesised audio — 8 kHz is plenty for mosquito frequencies
# (highest mosquito frequency ~1.5 kHz, Nyquist = SR/2)
SAMPLE_RATE = 8000


@dataclass
class SpeciesProfile:
    """Acoustic profile for a mosquito species."""
    code: str
    common_name: str
    scientific: str
    fundamental_hz: float        # Dominant wingbeat frequency
    harmonics: tuple             # Secondary frequencies (typical harmonics)
    freq_range: tuple            # Min and max expected frequency
    diseases: tuple              # Diseases this species transmits
    notes: str                   # Brief diagnostic note


# Species profiles — based on published wingbeat literature
SPECIES_PROFILES: dict[str, SpeciesProfile] = {
    "aedes_albopictus": SpeciesProfile(
        code="aedes_albopictus",
        common_name="Asian Tiger Mosquito",
        scientific="Aedes albopictus",
        fundamental_hz=500.0,
        harmonics=(1000.0, 1500.0),
        freq_range=(450, 600),
        diseases=("Dengue", "Chikungunya", "Zika"),
        notes="Day-biting. Established in 13+ European countries. Tolerates cooler temperatures than A. aegypti.",
    ),
    "aedes_aegypti": SpeciesProfile(
        code="aedes_aegypti",
        common_name="Yellow Fever Mosquito",
        scientific="Aedes aegypti",
        fundamental_hz=520.0,
        harmonics=(1040.0, 1560.0),
        freq_range=(400, 700),
        diseases=("Dengue", "Yellow Fever", "Zika"),
        notes="Tropical/subtropical. Re-established Madeira, Cyprus. Most efficient dengue vector globally.",
    ),
    "anopheles_atroparvus": SpeciesProfile(
        code="anopheles_atroparvus",
        common_name="European Malaria Mosquito",
        scientific="Anopheles atroparvus",
        fundamental_hz=400.0,
        harmonics=(800.0, 1200.0),
        freq_range=(300, 500),
        diseases=("Malaria (P. vivax)",),
        notes="Native European malaria vector. Resurgence concern under climate warming.",
    ),
    "culex_pipiens": SpeciesProfile(
        code="culex_pipiens",
        common_name="Northern House Mosquito",
        scientific="Culex pipiens",
        fundamental_hz=380.0,
        harmonics=(760.0, 1140.0),
        freq_range=(350, 450),
        diseases=("West Nile virus", "Usutu virus", "Japanese encephalitis"),
        notes="Widely distributed across Europe. Primary West Nile vector. Bridge vector to humans.",
    ),
}


def synthesise_wingbeat(
    species_code: str,
    duration_s: float = 2.5,
    sample_rate: int = SAMPLE_RATE,
    noise_floor: float = 0.04,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Synthesise audio that mimics a mosquito wingbeat — designed to sound
    genuinely buzz-like, not a clean sine tone.

    Realism techniques used:
      1. Frequency wobble (vibrato) — mosquitoes don't fly at exactly one
         frequency; the fundamental drifts ±5-10 Hz over time
      2. Amplitude jitter — wing strokes are not perfectly regular, so the
         envelope wavers irregularly
      3. Multiple harmonics (4 of them) with realistic falloff
      4. Subtle slow amplitude swells — mimics the mosquito approaching/
         receding from the microphone
      5. Pink-ish noise floor — matches a recording environment

    Returns: numpy array of float32 samples in [-1, 1].
    """
    if species_code not in SPECIES_PROFILES:
        raise ValueError(f"Unknown species code: {species_code}")
    p = SPECIES_PROFILES[species_code]

    # Use species-derived seed by default for stable demo behaviour
    if seed is None:
        seed = hash(species_code) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    n_samples = int(duration_s * sample_rate)
    t = np.linspace(0, duration_s, n_samples, endpoint=False)

    # 1. Frequency wobble — slow modulation of the fundamental
    #    Mosquito wingbeat frequency drifts naturally over time
    wobble_rate_hz = 2.0 + rng.uniform(-0.5, 0.5)  # slow ~2 Hz wobble
    wobble_depth_hz = 8.0  # ±8 Hz wobble
    instantaneous_freq = p.fundamental_hz + wobble_depth_hz * np.sin(2 * np.pi * wobble_rate_hz * t)

    # Phase accumulation for variable frequency (chirp-style)
    phase = 2 * np.pi * np.cumsum(instantaneous_freq) / sample_rate

    # 2. Multiple harmonics with realistic falloff
    #    Real mosquitoes have prominent 2nd and 3rd harmonics
    signal = 1.0 * np.sin(phase)                      # fundamental
    signal += 0.55 * np.sin(2 * phase)                # 2nd harmonic (strong)
    signal += 0.35 * np.sin(3 * phase)                # 3rd harmonic
    signal += 0.15 * np.sin(4 * phase)                # 4th harmonic (faint)

    # 3. Amplitude jitter — irregular wing-stroke variation
    #    Two modulators: fast (~15 Hz, wing-stroke-rate jitter) and slow (~1 Hz, approach/recede)
    am_fast = 0.85 + 0.15 * np.sin(2 * np.pi * 15 * t + rng.uniform(0, 2 * np.pi))
    am_slow = 0.7 + 0.3 * (1 + np.sin(2 * np.pi * 0.8 * t + rng.uniform(0, 2 * np.pi))) / 2
    signal *= am_fast * am_slow

    # 4. Add small random amplitude bursts (~5% chance per 20ms window)
    burst_window = int(0.02 * sample_rate)
    n_windows = n_samples // burst_window
    for i in range(n_windows):
        if rng.random() < 0.05:
            start = i * burst_window
            burst_gain = rng.uniform(0.7, 1.3)
            signal[start:start + burst_window] *= burst_gain

    # 5. Pink-ish noise floor (1/f noise) — sounds more natural than white noise
    white = rng.standard_normal(n_samples)
    # Simple 1/f approximation via low-pass averaging
    pink = np.convolve(white, np.ones(8) / 8, mode="same")
    signal += pink * noise_floor

    # Smooth fade in/out to avoid clicks
    fade_samples = int(0.05 * sample_rate)
    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    signal[:fade_samples] *= fade_in
    signal[-fade_samples:] *= fade_out

    # Normalise to [-1, 1] with some headroom
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val * 0.85

    return signal.astype(np.float32)


def to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Convert a float32 audio array to WAV bytes for Streamlit audio playback."""
    # Convert to int16 PCM
    pcm = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def compute_spectrogram(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    window_size: int = 512,
    overlap: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute a magnitude spectrogram using short-time FFT.

    Returns:
        freqs: 1D array of frequency bins (Hz)
        times: 1D array of time bins (s)
        spec_db: 2D array of magnitudes in dB (freqs × times)
    """
    hop = int(window_size * (1 - overlap))
    n_windows = max(1, (len(audio) - window_size) // hop + 1)

    # Hann window for clean spectrum
    window = np.hanning(window_size)

    spec = np.zeros((window_size // 2 + 1, n_windows), dtype=np.float32)
    for i in range(n_windows):
        start = i * hop
        chunk = audio[start:start + window_size]
        if len(chunk) < window_size:
            chunk = np.pad(chunk, (0, window_size - len(chunk)))
        windowed = chunk * window
        fft_result = np.fft.rfft(windowed)
        spec[:, i] = np.abs(fft_result)

    # Convert to dB scale (with floor to avoid log(0))
    spec_db = 20 * np.log10(spec + 1e-8)

    freqs = np.fft.rfftfreq(window_size, d=1 / sample_rate)
    times = np.arange(n_windows) * hop / sample_rate

    return freqs, times, spec_db


def dominant_frequency(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """
    Find the dominant frequency in an audio sample using FFT peak detection.

    Returns the frequency (Hz) of the highest-magnitude FFT bin.
    """
    # Use a Hann window over the whole signal for stable peak detection
    n = len(audio)
    windowed = audio * np.hanning(n)
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1 / sample_rate)

    # Mask out very-low frequencies (DC + power-line noise) below 100 Hz
    valid = freqs >= 100
    if not valid.any():
        return 0.0

    peak_idx = np.argmax(spectrum[valid])
    return float(freqs[valid][peak_idx])


def classify_species(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    """
    Classify a mosquito species based on its dominant wingbeat frequency.

    This is a deliberately simple rule-based classifier suitable for the
    demo. In production, this is replaced by a TFLite model trained on
    real wingbeat recordings (e.g. HumBug dataset, Oxford).

    Returns a dict with:
        - species: SpeciesProfile of best match
        - confidence: float in [0, 1]
        - dominant_hz: detected dominant frequency
        - all_scores: dict of species_code -> raw similarity score
        - in_known_range: bool, True if dominant freq is in the
          envelope of any known species; False suggests unknown/non-mosquito
    """
    dom = dominant_frequency(audio, sample_rate)

    # Check if frequency falls in any known mosquito range (200-800 Hz typical)
    in_mosquito_band = 200 <= dom <= 800

    # Score each species by how close the dominant frequency is to its
    # fundamental, weighted by whether it falls within the species' range
    scores = {}
    for code, profile in SPECIES_PROFILES.items():
        # Distance from fundamental (Gaussian similarity)
        sigma = 60.0  # Tolerance in Hz
        gaussian = np.exp(-((dom - profile.fundamental_hz) ** 2) / (2 * sigma ** 2))

        # Boost if within published frequency range
        in_range = profile.freq_range[0] <= dom <= profile.freq_range[1]
        range_boost = 1.0 if in_range else 0.5

        scores[code] = float(gaussian * range_boost)

    # Best match
    best_code = max(scores, key=scores.get)
    best_score = scores[best_code]

    # Normalise to probability-like confidence
    total = sum(scores.values()) or 1.0
    confidence = best_score / total

    # Check if this looks like a mosquito at all — if not, flag it
    in_known_range = False
    for profile in SPECIES_PROFILES.values():
        if profile.freq_range[0] <= dom <= profile.freq_range[1]:
            in_known_range = True
            break

    return {
        "species": SPECIES_PROFILES[best_code],
        "confidence": confidence,
        "dominant_hz": dom,
        "all_scores": scores,
        "in_known_range": in_known_range,
        "in_mosquito_band": in_mosquito_band,
    }


def load_audio_from_upload(uploaded_file, target_sr: int = SAMPLE_RATE) -> Optional[np.ndarray]:
    """
    Read an uploaded audio file (wav) into a float32 numpy array.

    Returns None if the file can't be parsed.

    For best results, the input should be mono WAV at 8 kHz+.
    Multi-channel files are downmixed to mono. Higher sample rates are
    used as-is (the FFT-based classifier handles arbitrary sample rates).
    """
    try:
        import wave
        with wave.open(uploaded_file, "rb") as wf:
            n_channels = wf.getnchannels()
            samp_width = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if samp_width == 2:
            audio_int = np.frombuffer(raw, dtype=np.int16)
            audio_float = audio_int.astype(np.float32) / 32768.0
        elif samp_width == 1:
            audio_int = np.frombuffer(raw, dtype=np.uint8)
            audio_float = (audio_int.astype(np.float32) - 128.0) / 128.0
        elif samp_width == 4:
            audio_int = np.frombuffer(raw, dtype=np.int32)
            audio_float = audio_int.astype(np.float32) / 2147483648.0
        else:
            return None

        # Downmix to mono if needed
        if n_channels > 1:
            audio_float = audio_float.reshape(-1, n_channels).mean(axis=1)

        # Limit to first 5 seconds to keep classification quick
        max_samples = 5 * sr
        if len(audio_float) > max_samples:
            audio_float = audio_float[:max_samples]

        return audio_float
    except Exception:
        return None


def render_spectrogram_plotly(audio: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """
    Build a plotly heatmap of the audio's spectrogram, focused on the
    mosquito-relevant frequency range (50-2000 Hz).

    Returns a plotly.graph_objects.Figure.
    """
    import plotly.graph_objects as go

    freqs, times, spec_db = compute_spectrogram(audio, sample_rate)

    # Focus on the mosquito band — 50 Hz to 2 kHz
    mask = (freqs >= 50) & (freqs <= 2000)

    fig = go.Figure(
        data=go.Heatmap(
            z=spec_db[mask, :],
            x=times,
            y=freqs[mask],
            colorscale=[
                [0.0, "#12005A"],   # Capgemini midnight for low magnitude
                [0.4, "#283593"],
                [0.7, "#12ABDB"],   # Capgemini cyan
                [0.9, "#00B5A4"],   # Capgemini teal
                [1.0, "#FFE66D"],   # Yellow for peaks
            ],
            colorbar=dict(
                title=dict(text="dB", font=dict(color="#1A1A2E")),
                tickfont=dict(color="#1A1A2E"),
            ),
            zsmooth="best",
        )
    )

    fig.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        height=350,
        margin=dict(l=70, r=20, t=20, b=50),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#1A1A2E", family="sans-serif"),
    )

    # Annotate the diagnostic frequency bands for each species
    for profile in SPECIES_PROFILES.values():
        fig.add_hline(
            y=profile.fundamental_hz,
            line=dict(color="rgba(255,255,255,0.3)", width=1, dash="dot"),
            annotation_text=f"{profile.scientific.split()[1]} ~{int(profile.fundamental_hz)}Hz",
            annotation_position="right",
            annotation_font=dict(size=9, color="rgba(255,255,255,0.7)"),
        )

    return fig
