"""Clinical EHR theme (Light & Dark), embedded dermoscopic SVG background, and Dermälyx brand identity.

Pure embedded CSS + static PNG brand lockup implementation:
- Loads the official static logo at assets/dermalyx_logo.png (never recreates via SVG).
- Zero external font CDNs (uses clean system medical sans-serif stack).
- Strictly presentation-only; performs zero ML inference or preprocessing logic.
"""

from __future__ import annotations

import base64
import html
import io
import math
from pathlib import Path
from typing import Any
from urllib.parse import quote

import streamlit as st
from PIL import Image, ImageOps

from i18n import get_diagnosis_label, t

SUPPORTED_THEMES = ("light", "dark")
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "dermalyx_logo.png"


def _normalize_theme(theme: str = "light") -> str:
    """Normalize UI theme mode to canonical 'light' or 'dark'."""
    val = str(theme).strip().lower()
    return val if val in SUPPORTED_THEMES else "light"


def _compact_html(markup: str) -> str:
    """Strip blank lines and leading line whitespace for safe CommonMark HTML blocks."""
    return "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())


def _escape_plain(text: Any) -> str:
    """Escape dynamic text for HTML while removing simple Markdown bold markers."""
    return html.escape(str(text).replace("**", ""), quote=True)


# Simple reusable inline SVG icons (no <defs> IDs, aria-hidden="true")
_ICON_VIEWPORT = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/>'
    '<line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/>'
    '<line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/></svg>'
)

_ICON_TRIAGE_RED = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)

_ICON_TRIAGE_GREEN = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
    '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
)

_ICON_TRIAGE_ORANGE = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/>'
    '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)

_ICON_CLINICAL_NOTE = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/>'
    '<line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>'
)

_ICON_UPLOAD_DERM = (
    '<svg width="42" height="42" viewBox="0 0 48 48" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="24" cy="24" r="18" stroke-opacity="0.35" stroke-dasharray="4 4"/>'
    '<circle cx="24" cy="24" r="11" stroke-opacity="0.8"/>'
    '<line x1="24" y1="6" x2="24" y2="11"/><line x1="24" y1="37" x2="24" y2="42"/>'
    '<line x1="6" y1="24" x2="11" y2="24"/><line x1="37" y1="24" x2="42" y2="24"/>'
    '<polyline points="20 23 24 19 28 23"/><line x1="24" y1="19" x2="24" y2="29"/></svg>'
)


def _build_dermoscopic_watermark_svg(theme: str = "light") -> str:
    """Build a subtle, tileable polarized dermoscopic optical watermark SVG.

    Includes:
    - Faint concentric optical lens rings
    - Precision crosshair reticle ticks
    - Millimeter calibration markings
    - Minimal hexagonal/cellular mesh geometry
    All strokes use very low opacity so clinical text stays razor-sharp in both modes.
    """
    is_dark = _normalize_theme(theme) == "dark"
    primary_stroke = "#94A3B8" if is_dark else "#0B1B3D"
    teal_stroke = "#14B8A6" if is_dark else "#0D9488"
    cyan_stroke = "#22D3EE" if is_dark else "#06B6D4"
    op_scale = 1.25 if is_dark else 1.0

    radial_ticks: list[str] = []
    cx, cy = 180.0, 180.0
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        is_cardinal = deg % 90 == 0
        is_major = deg % 45 == 0
        r_inner = 114.0 if is_cardinal else (117.0 if is_major else 120.0)
        r_outer = 126.0
        x1 = cx + r_inner * math.cos(rad)
        y1 = cy + r_inner * math.sin(rad)
        x2 = cx + r_outer * math.cos(rad)
        y2 = cy + r_outer * math.sin(rad)
        base_op = 0.065 if is_cardinal else (0.055 if is_major else 0.042)
        opacity = f"{min(0.11, base_op * op_scale):.3f}"
        width = "1.0" if is_cardinal else "0.7"
        radial_ticks.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{primary_stroke}" stroke-width="{width}" stroke-opacity="{opacity}"/>'
        )

    # Millimeter calibration ticks along horizontal & vertical crosshair axes
    mm_ticks: list[str] = []
    for offset in range(-100, 105, 10):
        if abs(offset) < 24:
            continue
        tick_half = 4.5 if offset % 50 == 0 else 2.2
        base_op = 0.06 if offset % 50 == 0 else 0.042
        opacity = f"{min(0.10, base_op * op_scale):.3f}"
        # Horizontal axis ticks
        hx = cx + offset
        mm_ticks.append(
            f'<line x1="{hx:.1f}" y1="{cy - tick_half:.1f}" x2="{hx:.1f}" y2="{cy + tick_half:.1f}" '
            f'stroke="{teal_stroke}" stroke-width="0.75" stroke-opacity="{opacity}"/>'
        )
        # Vertical axis ticks
        vy = cy + offset
        mm_ticks.append(
            f'<line x1="{cx - tick_half:.1f}" y1="{vy:.1f}" x2="{cx + tick_half:.1f}" y2="{vy:.1f}" '
            f'stroke="{teal_stroke}" stroke-width="0.75" stroke-opacity="{opacity}"/>'
        )

    # Minimal hexagonal / cellular mesh motifs positioned cleanly in tile corners
    hex_centers = [
        (54.0, 56.0),
        (82.0, 72.0),
        (54.0, 88.0),
        (306.0, 272.0),
        (278.0, 288.0),
        (306.0, 304.0),
        (304.0, 62.0),
        (58.0, 298.0),
    ]
    hex_paths: list[str] = []
    hex_r = 15.0
    hex_op = f"{min(0.08, 0.045 * op_scale):.3f}"
    for hx, hy in hex_centers:
        pts = [
            f"{hx + hex_r * math.cos(math.radians(60 * k)):.2f},"
            f"{hy + hex_r * math.sin(math.radians(60 * k)):.2f}"
            for k in range(6)
        ]
        hex_paths.append(
            f'<polygon points="{" ".join(pts)}" fill="none" stroke="{primary_stroke}" '
            f'stroke-width="0.7" stroke-opacity="{hex_op}"/>'
        )

    arc_op = f"{min(0.08, 0.045 * op_scale):.3f}"
    ring_op_1 = f"{min(0.09, 0.055 * op_scale):.3f}"
    ring_op_2 = f"{min(0.085, 0.048 * op_scale):.3f}"
    core_op = f"{min(0.10, 0.06 * op_scale):.3f}"
    axis_op = f"{min(0.085, 0.05 * op_scale):.3f}"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
  <g fill="none">
    <!-- Minimal hexagonal / cellular dermatological mesh -->
    {"".join(hex_paths)}

    <!-- Corner continuity optical arcs -->
    <circle cx="0" cy="0" r="56" stroke="{teal_stroke}" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="{arc_op}"/>
    <circle cx="360" cy="0" r="56" stroke="{teal_stroke}" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="{arc_op}"/>
    <circle cx="0" cy="360" r="56" stroke="{teal_stroke}" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="{arc_op}"/>
    <circle cx="360" cy="360" r="56" stroke="{teal_stroke}" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="{arc_op}"/>

    <!-- Concentric polarized dermoscopic optical lens rings -->
    <circle cx="180" cy="180" r="126" stroke="{primary_stroke}" stroke-width="0.85" stroke-opacity="{ring_op_1}"/>
    <circle cx="180" cy="180" r="96" stroke="{teal_stroke}" stroke-width="0.75" stroke-dasharray="4 6" stroke-opacity="{ring_op_1}"/>
    <circle cx="180" cy="180" r="60" stroke="{primary_stroke}" stroke-width="0.7" stroke-opacity="{ring_op_2}"/>
    <circle cx="180" cy="180" r="22" stroke="{cyan_stroke}" stroke-width="0.8" stroke-opacity="{core_op}"/>

    <!-- Precision crosshair reticle axes (open central aperture) -->
    <line x1="46" y1="180" x2="156" y2="180" stroke="{primary_stroke}" stroke-width="0.7" stroke-opacity="{axis_op}"/>
    <line x1="204" y1="180" x2="314" y2="180" stroke="{primary_stroke}" stroke-width="0.7" stroke-opacity="{axis_op}"/>
    <line x1="180" y1="46" x2="180" y2="156" stroke="{primary_stroke}" stroke-width="0.7" stroke-opacity="{axis_op}"/>
    <line x1="180" y1="204" x2="180" y2="314" stroke="{primary_stroke}" stroke-width="0.7" stroke-opacity="{axis_op}"/>

    <!-- Outer radial calibration ticks -->
    {"".join(radial_ticks)}

    <!-- Millimeter reticle markings -->
    {"".join(mm_ticks)}
  </g>
</svg>"""
    return svg


def get_dermoscopic_bg_data_uri(theme: str = "light") -> str:
    """Return a URL-encoded data:image/svg+xml URI for the dermoscopic watermark pattern."""
    svg = _build_dermoscopic_watermark_svg(theme=theme)
    return f"data:image/svg+xml;charset=utf-8,{quote(svg, safe='')}"


@st.cache_data(show_spinner=False)
def _load_brand_logo_data_uri(max_width: int = 1400) -> str:
    """Load assets/dermalyx_logo.png as a cached, display-scaled RGBA PNG data URI.

    Leaves the source asset untouched on disk and preserves full transparency.
    Returns "" safely if the asset file is missing or unreadable.
    """
    if not LOGO_PATH.exists():
        return ""
    try:
        with Image.open(LOGO_PATH) as img:
            logo = img.convert("RGBA") if img.mode != "RGBA" else img.copy()
        if logo.width > max_width:
            target_height = max(1, int(round(logo.height * (max_width / logo.width))))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
            logo = logo.resize((max_width, target_height), resample)
        buf = io.BytesIO()
        logo.save(buf, format="PNG", optimize=True)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return ""


def get_clinical_theme_css(theme: str = "light") -> str:
    """Return pure embedded CSS for the Clinical EHR design system (Light & Dark modes)."""
    mode = _normalize_theme(theme)
    is_dark = mode == "dark"
    bg_uri = get_dermoscopic_bg_data_uri(theme=mode)

    if is_dark:
        theme_vars = """
    color-scheme: dark;
    --bg-app: #0B1220;
    --bg-surface: #111C2E;
    --bg-surface-subtle: #18263C;
    --bg-sidebar: #111C2E;
    --bg-input: #0E1726;
    --bg-hover: #1B2B44;
    --text-primary: #F1F5F9;
    --text-heading: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-body-strong: #E2E8F0;
    --border-subtle: #24344C;
    --border-strong: #334155;
    --accent-teal: #14B8A6;
    --accent-teal-dark: #2DD4BF;
    --accent-teal-soft: rgba(20, 184, 166, 0.14);
    --accent-teal-border: rgba(45, 212, 191, 0.34);
    --accent-cyan: #22D3EE;
    --shadow-card: 0 10px 28px -8px rgba(0, 0, 0, 0.52);
    --shadow-sm: 0 4px 14px -6px rgba(0, 0, 0, 0.42);
    --glow-cyan: rgba(34, 211, 238, 0.07);
    --glow-teal: rgba(20, 184, 166, 0.07);
    --header-grad: linear-gradient(90deg, #0E1726 0%, #14B8A6 56%, #22D3EE 100%);
    --logo-plate-bg: #FFFFFF;
    --logo-plate-border: 1px solid rgba(20, 184, 166, 0.42);
    --logo-plate-radius: 14px;
    --logo-plate-pad: 0.65rem 1.35rem;
    --logo-plate-shadow: 0 8px 24px -6px rgba(0, 0, 0, 0.55);
    --btn-primary-bg: linear-gradient(135deg, #0F766E 0%, #14B8A6 100%);
    --btn-primary-border: #14B8A6;
    --btn-primary-hover: linear-gradient(135deg, #14B8A6 0%, #22D3EE 100%);
    --btn-primary-shadow: 0 6px 18px -6px rgba(20, 184, 166, 0.42);
    --code-badge-bg: #1E334D;
    --code-badge-text: #F8FAFC;
    --code-inline-bg: #18263C;
    --code-inline-text: #5EEAD4;
    --progress-track: #1E293B;
    --viewport-well-bg: #080E1A;
    --viewport-well-border: #24344C;
    --triage-red-bg: rgba(220, 38, 38, 0.16);
    --triage-red-border: rgba(248, 113, 113, 0.40);
    --triage-red-accent: #F87171;
    --triage-red-title: #FCA5A5;
    --triage-red-text: #FECACA;
    --triage-red-pill-bg: rgba(220, 38, 38, 0.24);
    --triage-red-pill-border: rgba(248, 113, 113, 0.46);
    --triage-green-bg: rgba(5, 150, 105, 0.16);
    --triage-green-border: rgba(52, 211, 153, 0.38);
    --triage-green-accent: #34D399;
    --triage-green-title: #6EE7B7;
    --triage-green-text: #D1FAE5;
    --triage-green-pill-bg: rgba(5, 150, 105, 0.24);
    --triage-green-pill-border: rgba(52, 211, 153, 0.46);
    --triage-orange-bg: rgba(217, 119, 6, 0.16);
    --triage-orange-border: rgba(251, 191, 36, 0.38);
    --triage-orange-accent: #FBBF24;
    --triage-orange-title: #FCD34D;
    --triage-orange-text: #FEF3C7;
    --triage-orange-pill-bg: rgba(217, 119, 6, 0.24);
    --triage-orange-pill-border: rgba(251, 191, 36, 0.46);
    --kpi-danger-bg: linear-gradient(180deg, #111C2E 0%, rgba(220, 38, 38, 0.18) 100%);
    --kpi-danger-border: rgba(248, 113, 113, 0.42);
    --kpi-danger-val: #FCA5A5;
    --kpi-safe-bg: linear-gradient(180deg, #111C2E 0%, rgba(20, 184, 166, 0.18) 100%);
    --kpi-safe-border: rgba(45, 212, 191, 0.38);
    --kpi-safe-val: #2DD4BF;
    --alert-info-bg: rgba(14, 165, 233, 0.14);
    --alert-info-border: rgba(56, 189, 248, 0.34);
    --alert-info-text: #E0F2FE;
    --tooltip-bg: #1E293B;
    --tooltip-text: #F8FAFC;
    --tooltip-border: #334155;
    --sidebar-shadow: 4px 0 28px -12px rgba(0, 0, 0, 0.55);"""
    else:
        theme_vars = """
    color-scheme: light;
    --bg-app: #F8FAFC;
    --bg-surface: #FFFFFF;
    --bg-surface-subtle: #F1F5F9;
    --bg-sidebar: #FFFFFF;
    --bg-input: #FFFFFF;
    --bg-hover: #F1F5F9;
    --text-primary: #0F172A;
    --text-heading: #0B1B3D;
    --text-secondary: #475569;
    --text-body-strong: #1E293B;
    --border-subtle: #E2E8F0;
    --border-strong: #CBD5E1;
    --accent-teal: #0D9488;
    --accent-teal-dark: #0F766E;
    --accent-teal-soft: #F0FDFA;
    --accent-teal-border: #CCFBF1;
    --accent-cyan: #06B6D4;
    --shadow-card: 0 6px 20px -6px rgba(11, 27, 61, 0.08);
    --shadow-sm: 0 2px 10px -4px rgba(11, 27, 61, 0.06);
    --glow-cyan: rgba(6, 182, 212, 0.055);
    --glow-teal: rgba(13, 148, 136, 0.05);
    --header-grad: linear-gradient(90deg, #0B1B3D 0%, #0D9488 58%, #06B6D4 100%);
    --logo-plate-bg: transparent;
    --logo-plate-border: none;
    --logo-plate-radius: 0;
    --logo-plate-pad: 0;
    --logo-plate-shadow: none;
    --btn-primary-bg: linear-gradient(135deg, #0B1B3D 0%, #0D9488 100%);
    --btn-primary-border: #0B1B3D;
    --btn-primary-hover: linear-gradient(135deg, #0D9488 0%, #0F766E 100%);
    --btn-primary-shadow: 0 6px 16px -6px rgba(11, 27, 61, 0.32);
    --code-badge-bg: #0B1B3D;
    --code-badge-text: #FFFFFF;
    --code-inline-bg: #F1F5F9;
    --code-inline-text: #0F766E;
    --progress-track: #E2E8F0;
    --viewport-well-bg: #0F172A;
    --viewport-well-border: #1E293B;
    --triage-red-bg: #FEF2F2;
    --triage-red-border: #FECACA;
    --triage-red-accent: #DC2626;
    --triage-red-title: #991B1B;
    --triage-red-text: #7F1D1D;
    --triage-red-pill-bg: #FEE2E2;
    --triage-red-pill-border: #FCA5A5;
    --triage-green-bg: #ECFDF5;
    --triage-green-border: #A7F3D0;
    --triage-green-accent: #059669;
    --triage-green-title: #065F46;
    --triage-green-text: #064E3B;
    --triage-green-pill-bg: #D1FAE5;
    --triage-green-pill-border: #6EE7B7;
    --triage-orange-bg: #FFFBEB;
    --triage-orange-border: #FDE68A;
    --triage-orange-accent: #D97706;
    --triage-orange-title: #92400E;
    --triage-orange-text: #78350F;
    --triage-orange-pill-bg: #FEF3C7;
    --triage-orange-pill-border: #FCD34D;
    --kpi-danger-bg: linear-gradient(180deg, #FFFFFF 0%, #FEF2F2 100%);
    --kpi-danger-border: #FECACA;
    --kpi-danger-val: #DC2626;
    --kpi-safe-bg: linear-gradient(180deg, #FFFFFF 0%, #F0FDFA 100%);
    --kpi-safe-border: #CCFBF1;
    --kpi-safe-val: #0F766E;
    --alert-info-bg: #EFF6FF;
    --alert-info-border: #BFDBFE;
    --alert-info-text: #1E3A8A;
    --tooltip-bg: #0F172A;
    --tooltip-text: #F8FAFC;
    --tooltip-border: #1E293B;
    --sidebar-shadow: 4px 0 24px -14px rgba(11, 27, 61, 0.08);"""

    return f"""
<style>
:root {{{theme_vars}
    /* Legacy aliases mapped to semantic theme tokens */
    --ehr-bg: var(--bg-app);
    --ehr-surface: var(--bg-surface);
    --ehr-surface-subtle: var(--bg-surface-subtle);
    --ehr-navy: var(--text-heading);
    --ehr-text: var(--text-primary);
    --ehr-text-muted: var(--text-secondary);
    --ehr-teal: var(--accent-teal);
    --ehr-teal-dark: var(--accent-teal-dark);
    --ehr-teal-soft: var(--accent-teal-soft);
    --ehr-cyan: var(--accent-cyan);
    --ehr-border: var(--border-subtle);
    --ehr-shadow: var(--shadow-card);
    --ehr-shadow-sm: var(--shadow-sm);
    --ehr-radius: 15px;
    --ehr-font: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}}

/* Global medical typography stack (offline-safe, zero CDN imports; preserves monospace & Material icons) */
html, body, .stApp {{
    font-family: var(--ehr-font) !important;
    color: var(--text-primary);
    background-color: var(--bg-app);
    -webkit-font-smoothing: antialiased;
}}

/* Main Clinical EHR Canvas + Polarized Glows + Embedded Dermoscopic SVG Watermark */
[data-testid="stAppViewContainer"] {{
    background-color: var(--bg-app) !important;
    color: var(--text-primary) !important;
    background-image:
        radial-gradient(circle at 90% 6%, var(--glow-cyan) 0%, rgba(6, 182, 212, 0.0) 42%),
        radial-gradient(circle at 8% 88%, var(--glow-teal) 0%, rgba(13, 148, 136, 0.0) 44%),
        url("{bg_uri}") !important;
    background-size: 100% 100%, 100% 100%, 360px 360px !important;
    background-repeat: no-repeat, no-repeat, repeat !important;
    background-attachment: fixed, fixed, fixed !important;
}}

/* Transparent top header bar — preserves sidebar expand/collapse & toolbar visibility in both modes */
[data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
}}

[data-testid="stHeader"] button,
[data-testid="stToolbar"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {{
    color: var(--text-primary) !important;
}}

[data-testid="stHeader"] button svg,
[data-testid="stToolbar"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {{
    color: var(--text-primary) !important;
    fill: currentColor !important;
}}

[data-testid="stToolbar"] {{
    color: var(--text-primary) !important;
}}

[data-testid="stToolbar"] button:hover {{
    background-color: var(--accent-teal-soft) !important;
    color: var(--accent-teal-dark) !important;
}}

/* Hide distracting Streamlit deploy / decoration / footer clutter */
.stDeployButton,
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"],
footer,
[data-testid="stFooter"] {{
    display: none !important;
}}

/* Tightened, balanced workspace container padding */
.block-container {{
    padding-top: 3.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1440px !important;
}}

@media (max-width: 768px) {{
    .block-container {{
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 3.5rem !important;
    }}
}}

/* Sidebar Surface & High-Contrast Controls */
[data-testid="stSidebar"] {{
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
    box-shadow: var(--sidebar-shadow);
    color: var(--text-primary) !important;
}}

[data-testid="stSidebar"] > div:first-child {{
    background-color: var(--bg-sidebar) !important;
}}

[data-testid="stSidebarContent"] {{
    padding-top: 1.25rem !important;
    padding-bottom: 1.75rem !important;
    color: var(--text-primary) !important;
}}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {{
    color: var(--text-heading) !important;
    letter-spacing: -0.015em;
    font-weight: 700 !important;
}}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {{
    color: var(--text-primary) !important;
}}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small {{
    color: var(--text-secondary) !important;
}}

[data-testid="stSidebar"] a,
.stApp a {{
    color: var(--accent-teal-dark) !important;
}}

[data-testid="stSidebar"] hr {{
    margin: 0.9rem 0 !important;
    border: none !important;
    border-top: 1px solid var(--border-subtle) !important;
}}

/* Sidebar Radio Pill Groups (Language & Theme Switchers) */
[data-testid="stSidebar"] [role="radiogroup"] {{
    background: var(--bg-app);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.25rem 0.5rem;
    gap: 0.5rem;
}}

[data-testid="stSidebar"] [role="radiogroup"] label,
[data-testid="stSidebar"] [role="radiogroup"] label p,
[data-testid="stSidebar"] [role="radiogroup"] span {{
    color: var(--text-primary) !important;
}}

/* Headings, Body Text, Captions, Inline Code & Spinners */
h1, h2, h3, h4 {{
    color: var(--text-heading);
    font-family: var(--ehr-font) !important;
    letter-spacing: -0.018em;
}}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {{
    color: var(--text-primary);
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    color: var(--text-secondary) !important;
}}

[data-testid="stSpinner"] *,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {{
    color: var(--text-primary) !important;
}}

code:not(pre code) {{
    background-color: var(--code-inline-bg) !important;
    color: var(--code-inline-text) !important;
    border: 1px solid var(--border-subtle);
    border-radius: 5px;
    padding: 0.1rem 0.35rem;
}}

pre {{
    background-color: var(--bg-surface-subtle) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px;
}}

/* Form Widgets: Slider, Selectbox, Dropdown Popover, Text Input, Checkbox, Admin Form */
[data-testid="stSlider"] label,
[data-testid="stSlider"] p,
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"],
[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    color: var(--text-primary) !important;
}}

[data-baseweb="select"] > div {{
    background-color: var(--bg-input) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
}}

[data-baseweb="select"] *,
[data-baseweb="select"] svg {{
    color: var(--text-primary) !important;
    fill: currentColor !important;
}}

/* Dropdown Portals (rendered outside stAppViewContainer under body) */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {{
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--text-primary) !important;
    box-shadow: var(--shadow-card) !important;
}}

[role="listbox"] [role="option"],
[data-baseweb="menu"] li {{
    background-color: transparent !important;
    color: var(--text-primary) !important;
}}

[role="listbox"] [role="option"]:hover,
[data-baseweb="menu"] li:hover,
[role="listbox"] [role="option"][aria-selected="true"] {{
    background-color: var(--accent-teal-soft) !important;
    color: var(--text-heading) !important;
}}

/* Tooltips (edge case in Dark Mode) */
[data-baseweb="tooltip"],
[data-baseweb="tooltip"] > div {{
    background-color: var(--tooltip-bg) !important;
    color: var(--tooltip-text) !important;
    border: 1px solid var(--tooltip-border) !important;
    border-radius: 8px !important;
    box-shadow: var(--shadow-sm) !important;
}}

[data-baseweb="tooltip"] * {{
    color: var(--tooltip-text) !important;
}}

/* Admin Password Gate Form */
[data-testid="stForm"] {{
    background-color: var(--bg-app) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: 0.9rem !important;
}}

[data-testid="stForm"] label,
[data-testid="stForm"] p,
[data-testid="stForm"] [data-testid="stCaptionContainer"] p {{
    color: var(--text-primary) !important;
}}

[data-testid="stTextInput"] input,
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="base-input"] {{
    background-color: var(--bg-input) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-strong) !important;
    border-radius: 10px !important;
}}

[data-testid="stTextInput"] input::placeholder {{
    color: var(--text-secondary) !important;
    opacity: 0.85 !important;
}}

[data-testid="stTextInput"] button,
[data-testid="stTextInput"] button svg {{
    color: var(--text-secondary) !important;
    fill: currentColor !important;
}}

[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p,
[data-testid="stCheckbox"] span {{
    color: var(--text-primary) !important;
}}

/* Dermälyx Hero-Centered Brand Header Card */
.dermalyx-header-card {{
    position: relative;
    overflow: hidden;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--accent-teal);
    border-radius: 16px;
    box-shadow: var(--shadow-card);
    padding: 2.25rem 1.5rem 0.95rem 1.5rem;
    margin-bottom: 0.75rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
}}

.dermalyx-logo-plate {{
    box-sizing: border-box;
    display: flex;
    align-items: center;
    justify-content: center;
    width: min(500px, 72%);
    max-width: 100%;
    background: var(--logo-plate-bg);
    border: var(--logo-plate-border);
    border-radius: var(--logo-plate-radius);
    padding: var(--logo-plate-pad);
    box-shadow: var(--logo-plate-shadow);
}}

.dermalyx-logo-img {{
    display: block;
    width: 100%;
    height: auto;
    max-height: 160px;
    aspect-ratio: 3 / 1;
    object-fit: contain;
}}

.dermalyx-brand-fallback {{
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--text-heading);
    line-height: 1.1;
}}

.dermalyx-brand-right {{
    position: absolute;
    top: 0.75rem;
    right: 1rem;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    max-width: calc(100% - 2rem);
}}

.dermalyx-cds-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.34rem 0.78rem;
    border-radius: 999px;
    background: var(--accent-teal-soft);
    border: 1px solid var(--accent-teal-border);
    color: var(--accent-teal-dark);
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    white-space: nowrap;
    max-width: 100%;
}}

.dermalyx-cds-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-teal);
    box-shadow: 0 0 0 3px rgba(20, 184, 166, 0.22);
    flex: 0 0 auto;
}}

@media (max-width: 1024px) {{
    .dermalyx-logo-plate {{
        width: min(420px, 80%);
    }}
    .dermalyx-logo-img {{
        max-height: 135px;
    }}
}}

@media (max-width: 768px) {{
    .dermalyx-header-card {{
        padding: 1rem 1rem 0.9rem 1rem;
    }}
    .dermalyx-logo-plate {{
        width: min(320px, 92%);
    }}
    .dermalyx-logo-img {{
        max-height: 105px;
    }}
    .dermalyx-brand-right {{
        position: static;
        margin-top: 0.55rem;
        justify-content: center;
        max-width: 100%;
    }}
    .dermalyx-cds-badge {{
        white-space: normal;
        text-align: center;
        line-height: 1.3;
    }}
}}

/* Reusable Clinical Cards & Primary Diagnostic Panels */
.clinical-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--ehr-radius);
    box-shadow: var(--shadow-card);
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}}

.clinical-card-primary {{
    position: relative;
    overflow: hidden;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--accent-teal);
    border-radius: var(--ehr-radius);
    box-shadow: var(--shadow-card);
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}}

/* Streamlit Native Bordered Containers & Expanders styled as EHR Cards */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--ehr-radius) !important;
    box-shadow: var(--shadow-card) !important;
}}

[data-testid="stExpander"] {{
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    box-shadow: var(--shadow-sm);
    overflow: hidden;
}}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {{
    font-weight: 600 !important;
    color: var(--text-heading) !important;
    background: transparent !important;
}}

[data-testid="stExpander"] summary svg {{
    color: var(--text-secondary) !important;
    fill: currentColor !important;
}}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border-top: 1px solid var(--border-subtle);
}}

/* Modern EHR Navigation Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.35rem 0.5rem;
    gap: 0.35rem;
    box-shadow: var(--shadow-sm);
    margin-bottom: 1.15rem;
    overflow-x: auto;
    flex-wrap: nowrap;
}}

[data-testid="stTabs"] [data-baseweb="tab"] {{
    height: auto !important;
    padding: 0.58rem 1.05rem !important;
    border-radius: 10px !important;
    color: var(--text-secondary) !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    border-bottom: 2.5px solid transparent !important;
    transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}}

[data-testid="stTabs"] [data-baseweb="tab"] p {{
    color: inherit !important;
    white-space: nowrap;
}}

[data-testid="stTabs"] [data-baseweb="tab"]:hover {{
    background-color: var(--bg-hover) !important;
    color: var(--text-heading) !important;
}}

[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {{
    background-color: var(--accent-teal-soft) !important;
    color: var(--text-heading) !important;
    border-bottom: 2.5px solid var(--accent-teal) !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    display: none !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* Clinical Action Buttons (Medical Navy / Surgical Teal) */
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {{
    font-family: var(--ehr-font) !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 0.52rem 1.1rem !important;
    border: 1px solid var(--border-strong) !important;
    background-color: var(--bg-surface) !important;
    color: var(--text-heading) !important;
    box-shadow: var(--shadow-sm);
    transition: all 0.16s ease !important;
}}

.stButton > button p,
.stDownloadButton > button p,
[data-testid="stFormSubmitButton"] > button p {{
    color: inherit !important;
}}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {{
    border-color: var(--accent-teal) !important;
    color: var(--accent-teal-dark) !important;
    background-color: var(--accent-teal-soft) !important;
    transform: translateY(-1px);
}}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
[data-testid="stFormSubmitButton"] > button:focus-visible {{
    outline: 2px solid var(--accent-teal) !important;
    outline-offset: 2px !important;
}}

.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"],
.stDownloadButton > button[data-testid="baseButton-primary"],
.stDownloadButton > button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"] {{
    background: var(--btn-primary-bg) !important;
    border: 1px solid var(--btn-primary-border) !important;
    color: #FFFFFF !important;
    box-shadow: var(--btn-primary-shadow);
}}

.stButton > button[kind="primary"] p,
.stButton > button[data-testid="baseButton-primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p,
.stDownloadButton > button[kind="primary"] p,
.stDownloadButton > button[data-testid="baseButton-primary"] p,
.stDownloadButton > button[data-testid="stBaseButton-primary"] p,
[data-testid="stFormSubmitButton"] > button[kind="primary"] p,
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"] p {{
    color: #FFFFFF !important;
}}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stDownloadButton > button[data-testid="baseButton-primary"]:hover,
.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] > button[data-testid="stBaseButton-primary"]:hover {{
    background: var(--btn-primary-hover) !important;
    border-color: var(--accent-teal-dark) !important;
    color: #FFFFFF !important;
}}

/* Alert / Clinical Notice Cards */
[data-testid="stAlert"] {{
    border-radius: 14px !important;
    border-width: 1px !important;
    box-shadow: var(--shadow-sm);
    background-color: var(--alert-info-bg) !important;
    border-color: var(--alert-info-border) !important;
    color: var(--alert-info-text) !important;
}}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {{
    color: inherit !important;
}}

[data-testid="stAlert"] [data-testid="stAlertContentError"] {{
    color: var(--triage-red-text) !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {{
    background-color: var(--triage-red-bg) !important;
    border-color: var(--triage-red-border) !important;
    color: var(--triage-red-text) !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {{
    background-color: var(--triage-orange-bg) !important;
    border-color: var(--triage-orange-border) !important;
    color: var(--triage-orange-text) !important;
}}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {{
    background-color: var(--triage-green-bg) !important;
    border-color: var(--triage-green-border) !important;
    color: var(--triage-green-text) !important;
}}

/* File Uploader Dropzone & Uploaded File Chip */
[data-testid="stFileUploaderDropzone"] {{
    background: var(--bg-input) !important;
    border: 1.5px dashed var(--border-strong) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    transition: border-color 0.16s ease, background-color 0.16s ease;
}}

[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--accent-teal) !important;
    background: var(--accent-teal-soft) !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzoneInstructions"] div {{
    color: var(--text-secondary) !important;
}}

[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--bg-surface) !important;
    color: var(--text-heading) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
}}

[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFile"] small {{
    color: var(--text-primary) !important;
}}

[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderDeleteBtn"] svg {{
    color: var(--text-secondary) !important;
    fill: currentColor !important;
}}

/* Progress Bars */
[data-testid="stProgressBar"] p,
[data-testid="stProgressBar"] [data-testid="stMarkdownContainer"] p {{
    color: var(--text-primary) !important;
}}

[data-testid="stProgressBar"] > div > div {{
    background-color: var(--progress-track) !important;
    border-radius: 999px !important;
}}

[data-testid="stProgressBar"] > div > div > div {{
    background: linear-gradient(90deg, #0F766E 0%, #14B8A6 55%, #22D3EE 100%) !important;
    border-radius: 999px !important;
}}

/* Clinical Tables */
[data-testid="stTable"] table {{
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border-radius: 12px !important;
    overflow: hidden;
    border: 1px solid var(--border-subtle) !important;
    box-shadow: var(--shadow-sm);
}}

[data-testid="stTable"] thead tr th {{
    background: var(--bg-surface-subtle) !important;
    color: var(--text-heading) !important;
    font-weight: 700 !important;
    border-bottom: 1px solid var(--border-subtle) !important;
    border-color: var(--border-subtle) !important;
}}

[data-testid="stTable"] tbody tr td,
[data-testid="stTable"] tbody tr th {{
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border-color: var(--border-subtle) !important;
}}

/* Clean Image Framing (Matplotlib PNGs stay strictly un-inverted) */
[data-testid="stImage"] img {{
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
    box-shadow: var(--shadow-sm);
    filter: none !important;
}}

/* ==========================================================================
   SESSION 3: CLINICAL EHR STUDIO, LIBRARY & DIAGNOSTIC COMPONENTS
   ========================================================================== */

/* 1. Dermoscopic Viewport Card */
.derm-viewport-card {{
    position: relative;
    overflow: hidden;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--accent-teal);
    border-radius: var(--ehr-radius);
    box-shadow: var(--shadow-card);
    padding: 1.05rem 1.15rem 1.15rem;
    margin: 0 0 1rem 0;
}}

.derm-viewport-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.85rem;
    flex-wrap: wrap;
}}

.derm-viewport-title {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--text-heading);
    letter-spacing: -0.01em;
}}

.derm-viewport-title svg {{
    color: var(--accent-teal);
    flex: 0 0 auto;
}}

.derm-viewport-badge {{
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    background: var(--accent-teal-soft);
    border: 1px solid var(--accent-teal-border);
    color: var(--accent-teal-dark);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}}

.derm-viewport-frame {{
    position: relative;
    background: var(--viewport-well-bg);
    border-radius: 12px;
    padding: 0.9rem;
    border: 1px solid var(--viewport-well-border);
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 220px;
}}

.derm-viewport-frame img {{
    display: block;
    width: 100%;
    height: auto;
    max-height: 420px;
    object-fit: contain;
    border-radius: 8px;
}}

.derm-corner {{
    position: absolute;
    width: 16px;
    height: 16px;
    pointer-events: none;
    border-color: rgba(20, 184, 166, 0.82);
    border-style: solid;
    border-width: 0;
}}

.derm-corner-tl {{
    top: 8px;
    left: 8px;
    border-top-width: 2px;
    border-left-width: 2px;
    border-top-left-radius: 4px;
}}

.derm-corner-tr {{
    top: 8px;
    right: 8px;
    border-top-width: 2px;
    border-right-width: 2px;
    border-top-right-radius: 4px;
}}

.derm-corner-bl {{
    bottom: 8px;
    left: 8px;
    border-bottom-width: 2px;
    border-left-width: 2px;
    border-bottom-left-radius: 4px;
}}

.derm-corner-br {{
    bottom: 8px;
    right: 8px;
    border-bottom-width: 2px;
    border-right-width: 2px;
    border-bottom-right-radius: 4px;
}}

.derm-meta-chips {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    margin-top: 0.9rem;
}}

.derm-meta-chip {{
    background: var(--bg-app);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.52rem 0.7rem;
    display: flex;
    flex-direction: column;
    gap: 0.14rem;
    min-width: 0;
}}

.derm-meta-label {{
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-secondary);
}}

.derm-meta-val {{
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--text-heading);
    font-variant-numeric: tabular-nums;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}}

/* 2. Expressive Triage Banner Cards */
.triage-banner {{
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.95rem;
    box-shadow: var(--shadow-sm);
    border: 1px solid var(--border-subtle);
    border-left-width: 4px;
}}

.triage-red {{
    background: var(--triage-red-bg);
    border-color: var(--triage-red-border);
    border-left-color: var(--triage-red-accent);
    color: var(--triage-red-text);
}}

.triage-green {{
    background: var(--triage-green-bg);
    border-color: var(--triage-green-border);
    border-left-color: var(--triage-green-accent);
    color: var(--triage-green-text);
}}

.triage-orange {{
    background: var(--triage-orange-bg);
    border-color: var(--triage-orange-border);
    border-left-color: var(--triage-orange-accent);
    color: var(--triage-orange-text);
}}

.triage-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.45rem;
}}

.triage-heading-group {{
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    min-width: 0;
    flex: 1 1 240px;
}}

.triage-icon-wrap {{
    flex: 0 0 auto;
    margin-top: 0.08rem;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.triage-red .triage-icon-wrap {{ color: var(--triage-red-accent); }}
.triage-green .triage-icon-wrap {{ color: var(--triage-green-accent); }}
.triage-orange .triage-icon-wrap {{ color: var(--triage-orange-accent); }}

.triage-kicker {{
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.88;
    margin-bottom: 0.1rem;
}}

.triage-title {{
    font-size: 1.02rem;
    font-weight: 800;
    line-height: 1.25;
    letter-spacing: -0.012em;
}}

.triage-red .triage-title {{ color: var(--triage-red-title); }}
.triage-green .triage-title {{ color: var(--triage-green-title); }}
.triage-orange .triage-title {{ color: var(--triage-orange-title); }}

.triage-pill {{
    display: inline-flex;
    align-items: center;
    padding: 0.3rem 0.72rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    flex: 0 0 auto;
}}

.triage-red .triage-pill {{
    background: var(--triage-red-pill-bg);
    border: 1px solid var(--triage-red-pill-border);
    color: var(--triage-red-title);
}}

.triage-green .triage-pill {{
    background: var(--triage-green-pill-bg);
    border: 1px solid var(--triage-green-pill-border);
    color: var(--triage-green-title);
}}

.triage-orange .triage-pill {{
    background: var(--triage-orange-pill-bg);
    border: 1px solid var(--triage-orange-pill-border);
    color: var(--triage-orange-title);
}}

.triage-desc {{
    margin: 0;
    font-size: 0.89rem;
    line-height: 1.5;
}}

/* 3. Prediction KPI Strip */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}}

.kpi-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.88rem 0.95rem;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.25rem;
    min-width: 0;
}}

.kpi-card-danger {{
    border-color: var(--kpi-danger-border);
    background: var(--kpi-danger-bg);
}}

.kpi-card-safe {{
    border-color: var(--kpi-safe-border);
    background: var(--kpi-safe-bg);
}}

.kpi-label {{
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: var(--text-secondary);
}}

.kpi-value {{
    font-size: 1.38rem;
    font-weight: 800;
    line-height: 1.18;
    color: var(--text-heading);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}}

.kpi-card-danger .kpi-value {{ color: var(--kpi-danger-val); }}
.kpi-card-safe .kpi-value {{ color: var(--kpi-safe-val); }}

.kpi-class-row {{
    display: flex;
    align-items: center;
    gap: 0.42rem;
    flex-wrap: wrap;
    margin-top: 0.05rem;
}}

.kpi-code-pill {{
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.5rem;
    border-radius: 6px;
    background: var(--code-badge-bg);
    color: var(--code-badge-text);
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}}

.kpi-diagnosis {{
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text-heading);
    line-height: 1.25;
}}

.kpi-sub {{
    font-size: 0.74rem;
    color: var(--text-secondary);
    line-height: 1.32;
    font-variant-numeric: tabular-nums;
}}

/* 4. Calibrated 7-Class Probability Distribution Bars */
.prob-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--ehr-radius);
    box-shadow: var(--shadow-sm);
    padding: 1.05rem 1.2rem 1.15rem;
    margin-bottom: 1rem;
}}

.prob-header {{
    margin-bottom: 0.85rem;
}}

.prob-title {{
    margin: 0;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-heading);
}}

.prob-sub {{
    margin: 0.18rem 0 0 0;
    font-size: 0.78rem;
    color: var(--text-secondary);
}}

.prob-list {{
    display: flex;
    flex-direction: column;
    gap: 0.72rem;
}}

.prob-row {{
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
}}

.prob-row-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
}}

.prob-row-left {{
    display: flex;
    align-items: center;
    gap: 0.45rem;
    min-width: 0;
    flex-wrap: wrap;
}}

.tier-pill {{
    display: inline-flex;
    align-items: center;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    white-space: nowrap;
}}

.tier-pill-mal {{
    background: var(--triage-red-bg);
    border: 1px solid var(--triage-red-border);
    color: var(--triage-red-title);
}}

.tier-pill-pre {{
    background: var(--triage-orange-bg);
    border: 1px solid var(--triage-orange-border);
    color: var(--triage-orange-title);
}}

.tier-pill-ben {{
    background: var(--accent-teal-soft);
    border: 1px solid var(--accent-teal-border);
    color: var(--accent-teal-dark);
}}

.prob-code {{
    display: inline-flex;
    align-items: center;
    padding: 0.12rem 0.44rem;
    border-radius: 6px;
    background: var(--bg-surface-subtle);
    border: 1px solid var(--border-subtle);
    color: var(--text-heading);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
}}

.prob-name {{
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--text-primary);
}}

.prob-pct {{
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--text-heading);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    flex: 0 0 auto;
}}

.prob-track {{
    width: 100%;
    height: 8px;
    background: var(--progress-track);
    border-radius: 999px;
    overflow: hidden;
}}

.prob-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}}

.prob-fill-mal {{
    background: linear-gradient(90deg, #DC2626 0%, #F43F5E 100%);
}}

.prob-fill-pre {{
    background: linear-gradient(90deg, #D97706 0%, #FBBF24 100%);
}}

.prob-fill-ben-top {{
    background: linear-gradient(90deg, #0D9488 0%, #22D3EE 100%);
}}

.prob-fill-ben {{
    background: linear-gradient(90deg, #64748B 0%, #14B8A6 100%);
}}

/* 5. Refined EHR Clinical Note Card */
.clinical-note-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-left: 4px solid var(--accent-teal);
    border-radius: 14px;
    box-shadow: var(--shadow-sm);
    padding: 1.15rem 1.35rem;
    margin-bottom: 0.45rem;
}}

.clinical-note-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
    padding-bottom: 0.55rem;
    border-bottom: 1px solid var(--border-subtle);
    flex-wrap: wrap;
}}

.clinical-note-title-wrap {{
    display: inline-flex;
    align-items: center;
    gap: 0.48rem;
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--text-heading);
}}

.clinical-note-title-wrap svg {{
    color: var(--accent-teal);
    flex: 0 0 auto;
}}

.clinical-note-badge {{
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    background: var(--bg-app);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}}

.clinical-note-body {{
    margin: 0;
    font-size: 0.95rem;
    line-height: 1.65;
    color: var(--text-body-strong);
}}

/* 6. Empty Studio Guidance Card */
.empty-studio-card {{
    background: var(--bg-surface);
    border: 1.5px dashed var(--border-strong);
    border-radius: 16px;
    box-shadow: var(--shadow-sm);
    padding: 2.35rem 1.75rem;
    margin: 0.4rem 0 1.2rem 0;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.65rem;
}}

.empty-studio-icon {{
    width: 66px;
    height: 66px;
    border-radius: 16px;
    background: var(--accent-teal-soft);
    border: 1px solid var(--accent-teal-border);
    color: var(--accent-teal);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.2rem;
}}

.empty-studio-title {{
    margin: 0;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--text-heading);
    letter-spacing: -0.015em;
}}

.empty-studio-text {{
    margin: 0;
    max-width: 560px;
    font-size: 0.94rem;
    line-height: 1.55;
    color: var(--text-primary);
}}

.empty-studio-hint {{
    margin: 0.15rem 0 0 0;
    font-size: 0.79rem;
    color: var(--text-secondary);
}}

/* 7. Skin Lesion Library Taxonomy Cards */
.taxonomy-tier-banner {{
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin: 1.15rem 0 0.85rem 0;
    border: 1px solid var(--border-subtle);
    border-left-width: 4px;
    box-shadow: var(--shadow-sm);
}}

.taxonomy-tier-red {{
    background: var(--triage-red-bg);
    border-color: var(--triage-red-border);
    border-left-color: var(--triage-red-accent);
}}

.taxonomy-tier-orange {{
    background: var(--triage-orange-bg);
    border-color: var(--triage-orange-border);
    border-left-color: var(--triage-orange-accent);
}}

.taxonomy-tier-green {{
    background: var(--triage-green-bg);
    border-color: var(--triage-green-border);
    border-left-color: var(--triage-green-accent);
}}

.taxonomy-tier-top {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 0.35rem;
}}

.taxonomy-tier-badge {{
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}}

.taxonomy-tier-red .taxonomy-tier-badge {{
    background: var(--triage-red-pill-bg);
    color: var(--triage-red-title);
}}

.taxonomy-tier-orange .taxonomy-tier-badge {{
    background: var(--triage-orange-pill-bg);
    color: var(--triage-orange-title);
}}

.taxonomy-tier-green .taxonomy-tier-badge {{
    background: var(--triage-green-pill-bg);
    color: var(--triage-green-title);
}}

.taxonomy-tier-title {{
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--text-heading);
}}

.taxonomy-tier-desc {{
    margin: 0;
    font-size: 0.88rem;
    line-height: 1.5;
    color: var(--text-body-strong);
}}

.taxonomy-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 0.5rem;
}}

.taxonomy-grid-4 {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 0.5rem;
}}

.taxonomy-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-top-width: 3.5px;
    border-radius: 14px;
    box-shadow: var(--shadow-sm);
    padding: 1rem 1.05rem;
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
    height: 100%;
    box-sizing: border-box;
}}

.taxonomy-card-mal {{ border-top-color: var(--triage-red-accent); }}
.taxonomy-card-pre {{ border-top-color: var(--triage-orange-accent); }}
.taxonomy-card-ben {{ border-top-color: var(--accent-teal); }}

.taxonomy-card-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    flex-wrap: wrap;
}}

.taxonomy-code {{
    display: inline-flex;
    align-items: center;
    padding: 0.16rem 0.52rem;
    border-radius: 7px;
    background: var(--code-badge-bg);
    color: var(--code-badge-text);
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.04em;
}}

.taxonomy-dx {{
    margin: 0.15rem 0 0 0;
    font-size: 0.98rem;
    font-weight: 800;
    color: var(--text-heading);
    line-height: 1.25;
}}

.taxonomy-sub {{
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--accent-teal-dark);
}}

.taxonomy-card-mal .taxonomy-sub {{ color: var(--triage-red-title); }}
.taxonomy-card-pre .taxonomy-sub {{ color: var(--triage-orange-title); }}

.taxonomy-desc {{
    margin: 0;
    font-size: 0.83rem;
    line-height: 1.5;
    color: var(--text-secondary);
}}

/* 8. Admin Tab 3 Diagnostic KPI Cards */
.admin-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.6rem 0 1rem 0;
}}

.admin-kpi-card {{
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--accent-teal);
    border-radius: 14px;
    box-shadow: var(--shadow-sm);
    padding: 0.95rem 1.15rem;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
}}

.admin-kpi-pass {{ border-top-color: var(--triage-green-accent); }}
.admin-kpi-fail {{ border-top-color: var(--triage-red-accent); }}

.admin-kpi-label {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: var(--text-secondary);
}}

.admin-kpi-value {{
    font-size: 1.22rem;
    font-weight: 800;
    color: var(--text-heading);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.015em;
}}

.admin-kpi-pass .admin-kpi-value {{ color: var(--triage-green-title); }}
.admin-kpi-fail .admin-kpi-value {{ color: var(--triage-red-title); }}

.admin-kpi-sub {{
    font-size: 0.77rem;
    color: var(--text-secondary);
}}

/* Responsive Adjustments */
@media (max-width: 1080px) {{
    .taxonomy-grid-4 {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (max-width: 768px) {{
    .kpi-grid,
    .derm-meta-chips,
    .taxonomy-grid-3,
    .taxonomy-grid-4,
    .admin-kpi-grid {{
        grid-template-columns: 1fr;
    }}
    .derm-viewport-frame {{
        padding: 0.65rem;
        min-height: 180px;
    }}
    .derm-viewport-frame img {{
        max-height: 320px;
    }}
    .clinical-note-card {{
        padding: 1rem 1.05rem;
    }}
}}
</style>
"""


def inject_clinical_theme(theme: str = "light") -> None:
    """Inject the Light or Dark Clinical EHR CSS and dermoscopic SVG background into Streamlit."""
    st.markdown(get_clinical_theme_css(theme=theme), unsafe_allow_html=True)


def build_brand_header_html(lang: str = "en", theme: str = "light") -> str:
    """Build compacted HTML for the hero-centered Dermälyx header using the official PNG lockup."""
    _ = _normalize_theme(theme)  # Theme styling is applied via CSS variables on :root
    brand_name = t("brand_name", lang)
    badge_text = _escape_plain(t("brand_nondiagnostic_badge", lang))
    logo_alt = _escape_plain(t("brand_logo_alt", lang))
    logo_uri = _load_brand_logo_data_uri(max_width=1400)

    if logo_uri:
        safe_uri = html.escape(logo_uri, quote=True)
        logo_block = (
            f'<div class="dermalyx-logo-plate">'
            f'<img src="{safe_uri}" alt="{logo_alt}" width="1400" height="467" class="dermalyx-logo-img" />'
            f'</div>'
        )
    else:
        logo_block = (
            f'<div class="dermalyx-logo-plate">'
            f'<span class="dermalyx-brand-fallback">{_escape_plain(brand_name)}</span>'
            f'</div>'
        )

    header_html = f"""
<header class="dermalyx-header-card" role="banner">
  {logo_block}
  <div class="dermalyx-brand-right">
    <span class="dermalyx-cds-badge">
      <span class="dermalyx-cds-dot" aria-hidden="true"></span>
      <span>{badge_text}</span>
    </span>
  </div>
</header>
"""
    return _compact_html(header_html)


def render_brand_header(lang: str = "en", theme: str = "light") -> None:
    """Render the responsive Dermälyx top clinical header card with the official PNG lockup."""
    st.markdown(build_brand_header_html(lang=lang, theme=theme), unsafe_allow_html=True)


def _encode_display_image_data_uri(image_to_process: Image.Image) -> str:
    """Create a browser-safe EXIF-oriented, display-resized data URI without altering source bytes.

    Safely normalizes all common PIL modes (RGB, RGBA, P, PA, L, LA, CMYK, I;16, I, F, 1):
    - Keeps true transparency as capped (<=1200px) optimized PNG.
    - Converts opaque alpha and non-RGB modes to RGB JPEG (Q88) to keep WebSocket payloads light.
    """
    display_img = ImageOps.exif_transpose(image_to_process).copy()

    # Normalize exotic bit-depths before LANCZOS resampling / JPEG encoding
    if display_img.mode.startswith("I;16"):
        display_img = display_img.point(lambda px: px * (1.0 / 256.0)).convert("L")
    elif display_img.mode in ("I", "F"):
        lo, hi = display_img.getextrema()
        span = float(hi - lo) if hi > lo else 1.0
        display_img = display_img.point(lambda px: (px - lo) * (255.0 / span)).convert("L")
    elif display_img.mode == "1":
        display_img = display_img.convert("L")

    has_alpha = display_img.mode in ("RGBA", "LA", "PA") or (
        display_img.mode == "P" and "transparency" in display_img.info
    )
    if has_alpha:
        if display_img.mode != "RGBA":
            display_img = display_img.convert("RGBA")
        # Convert fully opaque RGBA images to RGB JPEG for lightweight base64 payloads
        alpha_min, _ = display_img.getchannel("A").getextrema()
        if alpha_min == 255:
            has_alpha = False
            display_img = display_img.convert("RGB")
    elif display_img.mode != "RGB":
        display_img = display_img.convert("RGB")

    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
    display_img.thumbnail((1200, 1200), resample)

    buf = io.BytesIO()
    if has_alpha:
        display_img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        display_img.save(buf, format="JPEG", quality=88, optimize=True)
        mime = "image/jpeg"

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_lesion_viewport_html(
    img_data_uri: str,
    age: int | float,
    sex_label: str,
    site_label: str,
    lang: str = "en",
) -> str:
    """Build compacted HTML for the Dermoscopic Optical Viewport card."""
    title = _escape_plain(t("viewport_title", lang))
    badge = _escape_plain(t("viewport_badge", lang))
    age_lbl = _escape_plain(t("chip_age_label", lang))
    age_val = _escape_plain(t("chip_age_value", lang, age=int(age)))
    sex_lbl = _escape_plain(t("chip_sex_label", lang))
    sex_val = _escape_plain(sex_label)
    site_lbl = _escape_plain(t("chip_site_label", lang))
    site_val = _escape_plain(site_label)
    safe_uri = html.escape(img_data_uri, quote=True)
    alt_text = _escape_plain(t("tab1_preview_header", lang))

    markup = f"""
<figure class="derm-viewport-card">
  <div class="derm-viewport-header">
    <span class="derm-viewport-title">{_ICON_VIEWPORT}<span>{title}</span></span>
    <span class="derm-viewport-badge">{badge}</span>
  </div>
  <div class="derm-viewport-frame">
    <span class="derm-corner derm-corner-tl" aria-hidden="true"></span>
    <span class="derm-corner derm-corner-tr" aria-hidden="true"></span>
    <span class="derm-corner derm-corner-bl" aria-hidden="true"></span>
    <span class="derm-corner derm-corner-br" aria-hidden="true"></span>
    <img src="{safe_uri}" alt="{alt_text}" />
  </div>
  <figcaption class="derm-meta-chips">
    <div class="derm-meta-chip">
      <span class="derm-meta-label">{age_lbl}</span>
      <span class="derm-meta-val">{age_val}</span>
    </div>
    <div class="derm-meta-chip">
      <span class="derm-meta-label">{sex_lbl}</span>
      <span class="derm-meta-val">{sex_val}</span>
    </div>
    <div class="derm-meta-chip">
      <span class="derm-meta-label">{site_lbl}</span>
      <span class="derm-meta-val">{site_val}</span>
    </div>
  </figcaption>
</figure>
"""
    return _compact_html(markup)


def render_lesion_viewport(
    image_to_process: Image.Image,
    age: int | float,
    sex_label: str,
    site_label: str,
    lang: str = "en",
) -> None:
    """Render the Dermoscopic Optical Viewport card, falling back cleanly to st.image if encoding fails."""
    try:
        data_uri = _encode_display_image_data_uri(image_to_process)
        st.markdown(
            build_lesion_viewport_html(data_uri, age, sex_label, site_label, lang),
            unsafe_allow_html=True,
        )
    except Exception:
        st.subheader(t("tab1_preview_header", lang))
        st.image(image_to_process, width="stretch")
        st.info(
            t(
                "tab1_metadata_summary",
                lang,
                age=int(age),
                sex=sex_label,
                site=site_label,
            )
        )


def build_triage_banner_html(
    triage_status: str,
    triage_prefix: str,
    triage_decision: str,
    triage_desc: str,
    metric_pill: str,
) -> str:
    """Build compacted HTML for the expressive 3-tier clinical triage banner."""
    status_norm = triage_status if triage_status in ("red", "green", "orange") else "orange"
    icon_svg = {
        "red": _ICON_TRIAGE_RED,
        "green": _ICON_TRIAGE_GREEN,
        "orange": _ICON_TRIAGE_ORANGE,
    }[status_norm]

    markup = f"""
<section class="triage-banner triage-{status_norm}" role="status" aria-live="polite">
  <div class="triage-top">
    <div class="triage-heading-group">
      <div class="triage-icon-wrap">{icon_svg}</div>
      <div>
        <div class="triage-kicker">{_escape_plain(triage_prefix)}</div>
        <div class="triage-title">{_escape_plain(triage_decision)}</div>
      </div>
    </div>
    <span class="triage-pill">{_escape_plain(metric_pill)}</span>
  </div>
  <p class="triage-desc">{_escape_plain(triage_desc)}</p>
</section>
"""
    return _compact_html(markup)


def render_triage_banner(
    triage_status: str,
    triage_prefix: str,
    triage_decision: str,
    triage_desc: str,
    metric_pill: str,
) -> None:
    """Render the Daylight Clinical triage banner."""
    st.markdown(
        build_triage_banner_html(
            triage_status=triage_status,
            triage_prefix=triage_prefix,
            triage_decision=triage_decision,
            triage_desc=triage_desc,
            metric_pill=metric_pill,
        ),
        unsafe_allow_html=True,
    )


def build_kpi_strip_html(
    predicted_class_code: str,
    diagnosis_label: str,
    confidence: float,
    malignant_mass: float,
    malignant_threshold: float,
    lang: str = "en",
) -> str:
    """Build compacted HTML for the 3-card clinical prediction KPI strip."""
    threshold_pct = f"{malignant_threshold * 100:.1f}"
    is_elevated = malignant_mass >= malignant_threshold
    mass_card_cls = "kpi-card kpi-card-danger" if is_elevated else "kpi-card kpi-card-safe"
    mass_sub_key = "kpi_malignant_above" if is_elevated else "kpi_malignant_below"
    code_lower = str(predicted_class_code).lower()
    if code_lower in ("mel", "bcc"):
        class_tier_sub = t("risk_malignant", lang)
    elif code_lower == "akiec":
        class_tier_sub = t("risk_precancerous", lang)
    else:
        class_tier_sub = t("risk_benign", lang)

    markup = f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <span class="kpi-label">{_escape_plain(t("kpi_top_class_label", lang))}</span>
    <div class="kpi-class-row">
      <span class="kpi-code-pill">{_escape_plain(predicted_class_code.upper())}</span>
      <span class="kpi-diagnosis">{_escape_plain(diagnosis_label)}</span>
    </div>
    <span class="kpi-sub">{_escape_plain(class_tier_sub)}</span>
  </div>
  <div class="kpi-card">
    <span class="kpi-label">{_escape_plain(t("kpi_confidence_label", lang))}</span>
    <div class="kpi-value">{confidence:.2%}</div>
    <span class="kpi-sub">{_escape_plain(t("kpi_confidence_sub", lang))}</span>
  </div>
  <div class="{mass_card_cls}">
    <span class="kpi-label">{_escape_plain(t("kpi_malignant_mass_label", lang))}</span>
    <div class="kpi-value">{malignant_mass:.2%}</div>
    <span class="kpi-sub">{_escape_plain(t(mass_sub_key, lang, threshold_pct=threshold_pct))}</span>
  </div>
</div>
"""
    return _compact_html(markup)


def render_kpi_strip(
    predicted_class_code: str,
    diagnosis_label: str,
    confidence: float,
    malignant_mass: float,
    malignant_threshold: float,
    lang: str = "en",
) -> None:
    """Render the 3-card prediction KPI strip."""
    st.markdown(
        build_kpi_strip_html(
            predicted_class_code=predicted_class_code,
            diagnosis_label=diagnosis_label,
            confidence=confidence,
            malignant_mass=malignant_mass,
            malignant_threshold=malignant_threshold,
            lang=lang,
        ),
        unsafe_allow_html=True,
    )


def build_probability_bars_html(
    prob_rows: list[dict[str, Any]],
    lang: str = "en",
) -> str:
    """Build compacted HTML for calibrated 7-class horizontal probability bars."""
    rows_html: list[str] = []
    seen_top_benign = False
    for row in prob_rows:
        code = str(row["code"]).lower()
        diagnosis = _escape_plain(row["diagnosis"])
        prob_val = float(row["prob"])
        pct = max(0.0, min(100.0, prob_val * 100.0))

        if code in ("mel", "bcc"):
            pill_cls = "tier-pill tier-pill-mal"
            pill_text = _escape_plain(t("risk_malignant", lang))
            fill_cls = "prob-fill prob-fill-mal"
        elif code == "akiec":
            pill_cls = "tier-pill tier-pill-pre"
            pill_text = _escape_plain(t("risk_precancerous", lang))
            fill_cls = "prob-fill prob-fill-pre"
        else:
            pill_cls = "tier-pill tier-pill-ben"
            pill_text = _escape_plain(t("risk_benign", lang))
            if not seen_top_benign:
                fill_cls = "prob-fill prob-fill-ben-top"
                seen_top_benign = True
            else:
                fill_cls = "prob-fill prob-fill-ben"

        width_style = f"width:{pct:.2f}%;"
        if 0.0 < pct < 0.5:
            width_style += "min-width:3px;"

        rows_html.append(
            f"""<div class="prob-row">
<div class="prob-row-top">
<div class="prob-row-left">
<span class="{pill_cls}">{pill_text}</span>
<span class="prob-code">{_escape_plain(code.upper())}</span>
<span class="prob-name">{diagnosis}</span>
</div>
<span class="prob-pct">{prob_val:.2%}</span>
</div>
<div class="prob-track"><div class="{fill_cls}" style="{width_style}"></div></div>
</div>"""
        )

    markup = f"""
<section class="prob-card">
  <div class="prob-header">
    <h4 class="prob-title">{_escape_plain(t("prob_section_title", lang))}</h4>
    <p class="prob-sub">{_escape_plain(t("prob_section_sub", lang))}</p>
  </div>
  <div class="prob-list">
    {"".join(rows_html)}
  </div>
</section>
"""
    return _compact_html(markup)


def render_probability_bars(prob_rows: list[dict[str, Any]], lang: str = "en") -> None:
    """Render the calibrated 7-class probability distribution card."""
    st.markdown(build_probability_bars_html(prob_rows, lang), unsafe_allow_html=True)


def build_clinical_note_card_html(note_text: str, lang: str = "en") -> str:
    """Build compacted HTML for the refined EHR Clinical Note card."""
    title = _escape_plain(t("clinical_note_card_title", lang))
    badge = _escape_plain(t("clinical_note_card_badge", lang))
    body = html.escape(str(note_text), quote=True).replace("\n", "<br/>")

    markup = f"""
<section class="clinical-note-card">
  <div class="clinical-note-header">
    <span class="clinical-note-title-wrap">{_ICON_CLINICAL_NOTE}<span>{title}</span></span>
    <span class="clinical-note-badge">{badge}</span>
  </div>
  <p class="clinical-note-body">{body}</p>
</section>
"""
    return _compact_html(markup)


def render_clinical_note_card(note_text: str, caption_text: str, lang: str = "en") -> None:
    """Render the EHR clinical note card with its neutral/role-appropriate caption underneath."""
    st.markdown(build_clinical_note_card_html(note_text, lang), unsafe_allow_html=True)
    st.caption(caption_text)


def build_empty_studio_html(guidance_text: str, lang: str = "en") -> str:
    """Build compacted HTML for the calm Empty Studio Guidance card."""
    title = _escape_plain(t("empty_studio_title", lang))
    guidance = _escape_plain(guidance_text)
    hint = _escape_plain(t("empty_studio_hint", lang))

    markup = f"""
<section class="empty-studio-card">
  <div class="empty-studio-icon">{_ICON_UPLOAD_DERM}</div>
  <h3 class="empty-studio-title">{title}</h3>
  <p class="empty-studio-text">{guidance}</p>
  <p class="empty-studio-hint">{hint}</p>
</section>
"""
    return _compact_html(markup)


def render_empty_studio_card(guidance_text: str, lang: str = "en") -> None:
    """Render the calm Daylight EHR empty studio welcome card."""
    st.markdown(build_empty_studio_html(guidance_text, lang), unsafe_allow_html=True)


def build_taxonomy_tier_banner_html(
    tier_kind: str,
    badge_text: str,
    title_text: str,
    desc_text: str,
) -> str:
    """Build compacted HTML for a Tab 2 risk-tier banner."""
    kind = tier_kind if tier_kind in ("red", "orange", "green") else "green"
    markup = f"""
<section class="taxonomy-tier-banner taxonomy-tier-{kind}">
  <div class="taxonomy-tier-top">
    <span class="taxonomy-tier-badge">{_escape_plain(badge_text)}</span>
    <span class="taxonomy-tier-title">{_escape_plain(title_text)}</span>
  </div>
  <p class="taxonomy-tier-desc">{_escape_plain(desc_text)}</p>
</section>
"""
    return _compact_html(markup)


def build_taxonomy_cards_grid_html(
    cards: list[dict[str, str]],
    cols: int = 3,
) -> str:
    """Build compacted HTML for an equal-height Skin Lesion Library card grid."""
    grid_cls = "taxonomy-grid-4" if cols == 4 else "taxonomy-grid-3"
    items: list[str] = []
    for card in cards:
        variant = card.get("variant", "ben")
        card_cls = f"taxonomy-card taxonomy-card-{variant}"
        pill_cls = f"tier-pill tier-pill-{variant}"
        items.append(
            f"""<article class="{card_cls}">
<div class="taxonomy-card-top">
<span class="taxonomy-code">{_escape_plain(card["code"].upper())}</span>
<span class="{pill_cls}">{_escape_plain(card["badge"])}</span>
</div>
<h4 class="taxonomy-dx">{_escape_plain(card["diagnosis"])}</h4>
<div class="taxonomy-sub">{_escape_plain(card["subtitle"])}</div>
<p class="taxonomy-desc">{_escape_plain(card["desc"])}</p>
</article>"""
        )

    markup = f"""
<div class="{grid_cls}">
  {"".join(items)}
</div>
"""
    return _compact_html(markup)


def render_skin_lesion_library(
    lang: str,
    malignant_threshold_pct: str,
    confidence_threshold_pct: str,
) -> None:
    """Render Tab 2's 3-Tier Risk Hierarchy Skin Lesion Library in clean Daylight EHR cards."""
    st.subheader(t("tab2_header", lang))
    st.markdown(t("tab2_intro", lang))

    # Tier 1: High Risk — Malignant & Pre-Cancerous
    st.markdown(
        build_taxonomy_tier_banner_html(
            tier_kind="red",
            badge_text=t("tab2_tier1_badge", lang),
            title_text=t("tab2_tier1_title", lang),
            desc_text=t(
                "tab2_tier1_desc",
                lang,
                malignant_threshold_pct=malignant_threshold_pct,
            ),
        ),
        unsafe_allow_html=True,
    )
    tier1_cards = [
        {
            "code": "mel",
            "variant": "mal",
            "badge": t("risk_malignant", lang),
            "diagnosis": get_diagnosis_label("mel", lang),
            "subtitle": t("tab2_mel_subtitle", lang),
            "desc": t("tab2_mel_desc", lang),
        },
        {
            "code": "bcc",
            "variant": "mal",
            "badge": t("risk_malignant", lang),
            "diagnosis": get_diagnosis_label("bcc", lang),
            "subtitle": t("tab2_bcc_subtitle", lang),
            "desc": t("tab2_bcc_desc", lang),
        },
        {
            "code": "akiec",
            "variant": "pre",
            "badge": t("risk_precancerous", lang),
            "diagnosis": get_diagnosis_label("akiec", lang),
            "subtitle": t("tab2_akiec_subtitle", lang),
            "desc": t("tab2_akiec_desc", lang),
        },
    ]
    st.markdown(build_taxonomy_cards_grid_html(tier1_cards, cols=3), unsafe_allow_html=True)

    # Tier 2: Moderate Risk — Review Required
    st.markdown(
        build_taxonomy_tier_banner_html(
            tier_kind="orange",
            badge_text=t("tab2_tier2_badge", lang),
            title_text=t("tab2_tier2_title", lang),
            desc_text=t(
                "tab2_tier2_desc",
                lang,
                confidence_threshold_pct=confidence_threshold_pct,
            ),
        ),
        unsafe_allow_html=True,
    )

    # Tier 3: Low Risk — Benign Conditions
    st.markdown(
        build_taxonomy_tier_banner_html(
            tier_kind="green",
            badge_text=t("tab2_tier3_badge", lang),
            title_text=t("tab2_tier3_title", lang),
            desc_text=t(
                "tab2_tier3_desc",
                lang,
                confidence_threshold_pct=confidence_threshold_pct,
                malignant_threshold_pct=malignant_threshold_pct,
            ),
        ),
        unsafe_allow_html=True,
    )
    tier3_cards = [
        {
            "code": "nv",
            "variant": "ben",
            "badge": t("risk_benign", lang),
            "diagnosis": get_diagnosis_label("nv", lang),
            "subtitle": t("tab2_nv_subtitle", lang),
            "desc": t("tab2_nv_desc", lang),
        },
        {
            "code": "bkl",
            "variant": "ben",
            "badge": t("risk_benign", lang),
            "diagnosis": get_diagnosis_label("bkl", lang),
            "subtitle": t("tab2_bkl_subtitle", lang),
            "desc": t("tab2_bkl_desc", lang),
        },
        {
            "code": "vasc",
            "variant": "ben",
            "badge": t("risk_benign", lang),
            "diagnosis": get_diagnosis_label("vasc", lang),
            "subtitle": t("tab2_vasc_subtitle", lang),
            "desc": t("tab2_vasc_desc", lang),
        },
        {
            "code": "df",
            "variant": "ben",
            "badge": t("risk_benign", lang),
            "diagnosis": get_diagnosis_label("df", lang),
            "subtitle": t("tab2_df_subtitle", lang),
            "desc": t("tab2_df_desc", lang),
        },
    ]
    st.markdown(build_taxonomy_cards_grid_html(tier3_cards, cols=4), unsafe_allow_html=True)


def build_admin_diagnostics_kpis_html(
    temp: float,
    sanity_passed: bool,
    sanity_status_str: str,
    lang: str = "en",
) -> str:
    """Build compacted HTML for Admin-only Tab 3 calibration & logit sanity KPI cards."""
    logit_cls = "admin-kpi-card admin-kpi-pass" if sanity_passed else "admin-kpi-card admin-kpi-fail"
    markup = f"""
<div class="admin-kpi-grid">
  <div class="admin-kpi-card">
    <span class="admin-kpi-label">{_escape_plain(t("tab3_kpi_temp_label", lang))}</span>
    <div class="admin-kpi-value">T = {float(temp):.6f}</div>
    <span class="admin-kpi-sub">{_escape_plain(t("tab3_kpi_temp_sub", lang))}</span>
  </div>
  <div class="{logit_cls}">
    <span class="admin-kpi-label">{_escape_plain(t("tab3_kpi_logit_label", lang))}</span>
    <div class="admin-kpi-value">{_escape_plain(sanity_status_str)}</div>
    <span class="admin-kpi-sub">{_escape_plain(t("tab3_kpi_logit_sub", lang))}</span>
  </div>
</div>
"""
    return _compact_html(markup)


def render_admin_diagnostics_kpis(
    temp: float,
    sanity_passed: bool,
    sanity_status_str: str,
    lang: str = "en",
) -> None:
    """Render Tab 3's Daylight EHR diagnostic KPI cards (Admin View only)."""
    st.markdown(
        build_admin_diagnostics_kpis_html(
            temp=temp,
            sanity_passed=sanity_passed,
            sanity_status_str=sanity_status_str,
            lang=lang,
        ),
        unsafe_allow_html=True,
    )
