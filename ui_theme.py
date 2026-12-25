"""Daylight Clinical EHR theme, embedded dermoscopic SVG background, and Dermälyx brand identity.

Pure embedded CSS + inline SVG implementation:
- Zero external image files.
- Zero external font CDNs (uses clean system medical sans-serif stack).
- Strictly presentation-only; performs zero ML inference or preprocessing logic.
"""

from __future__ import annotations

import base64
import html
import io
import math
from typing import Any
from urllib.parse import quote

import streamlit as st
from PIL import Image, ImageOps

from i18n import get_diagnosis_label, t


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


def _build_dermoscopic_watermark_svg() -> str:
    """Build a subtle, tileable polarized dermoscopic optical watermark SVG.

    Includes:
    - Faint concentric optical lens rings
    - Precision crosshair reticle ticks
    - Millimeter calibration markings
    - Minimal hexagonal/cellular mesh geometry
    All strokes use very low opacity (~0.035-0.065) so clinical text stays razor-sharp.
    """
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
        opacity = "0.065" if is_cardinal else ("0.055" if is_major else "0.042")
        width = "1.0" if is_cardinal else "0.7"
        radial_ticks.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#0B1B3D" stroke-width="{width}" stroke-opacity="{opacity}"/>'
        )

    # Millimeter calibration ticks along horizontal & vertical crosshair axes
    mm_ticks: list[str] = []
    for offset in range(-100, 105, 10):
        if abs(offset) < 24:
            continue
        tick_half = 4.5 if offset % 50 == 0 else 2.2
        opacity = "0.06" if offset % 50 == 0 else "0.042"
        # Horizontal axis ticks
        hx = cx + offset
        mm_ticks.append(
            f'<line x1="{hx:.1f}" y1="{cy - tick_half:.1f}" x2="{hx:.1f}" y2="{cy + tick_half:.1f}" '
            f'stroke="#0D9488" stroke-width="0.75" stroke-opacity="{opacity}"/>'
        )
        # Vertical axis ticks
        vy = cy + offset
        mm_ticks.append(
            f'<line x1="{cx - tick_half:.1f}" y1="{vy:.1f}" x2="{cx + tick_half:.1f}" y2="{vy:.1f}" '
            f'stroke="#0D9488" stroke-width="0.75" stroke-opacity="{opacity}"/>'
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
    for hx, hy in hex_centers:
        pts = [
            f"{hx + hex_r * math.cos(math.radians(60 * k)):.2f},"
            f"{hy + hex_r * math.sin(math.radians(60 * k)):.2f}"
            for k in range(6)
        ]
        hex_paths.append(
            f'<polygon points="{" ".join(pts)}" fill="none" stroke="#0B1B3D" '
            f'stroke-width="0.7" stroke-opacity="0.045"/>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
  <g fill="none">
    <!-- Minimal hexagonal / cellular dermatological mesh -->
    {"".join(hex_paths)}

    <!-- Corner continuity optical arcs -->
    <circle cx="0" cy="0" r="56" stroke="#0D9488" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="0.045"/>
    <circle cx="360" cy="0" r="56" stroke="#0D9488" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="0.045"/>
    <circle cx="0" cy="360" r="56" stroke="#0D9488" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="0.045"/>
    <circle cx="360" cy="360" r="56" stroke="#0D9488" stroke-width="0.7" stroke-dasharray="3 6" stroke-opacity="0.045"/>

    <!-- Concentric polarized dermoscopic optical lens rings -->
    <circle cx="180" cy="180" r="126" stroke="#0B1B3D" stroke-width="0.85" stroke-opacity="0.055"/>
    <circle cx="180" cy="180" r="96" stroke="#0D9488" stroke-width="0.75" stroke-dasharray="4 6" stroke-opacity="0.055"/>
    <circle cx="180" cy="180" r="60" stroke="#0B1B3D" stroke-width="0.7" stroke-opacity="0.048"/>
    <circle cx="180" cy="180" r="22" stroke="#06B6D4" stroke-width="0.8" stroke-opacity="0.06"/>

    <!-- Precision crosshair reticle axes (open central aperture) -->
    <line x1="46" y1="180" x2="156" y2="180" stroke="#0B1B3D" stroke-width="0.7" stroke-opacity="0.05"/>
    <line x1="204" y1="180" x2="314" y2="180" stroke="#0B1B3D" stroke-width="0.7" stroke-opacity="0.05"/>
    <line x1="180" y1="46" x2="180" y2="156" stroke="#0B1B3D" stroke-width="0.7" stroke-opacity="0.05"/>
    <line x1="180" y1="204" x2="180" y2="314" stroke="#0B1B3D" stroke-width="0.7" stroke-opacity="0.05"/>

    <!-- Outer radial calibration ticks -->
    {"".join(radial_ticks)}

    <!-- Millimeter reticle markings -->
    {"".join(mm_ticks)}
  </g>
</svg>"""
    return svg


def get_dermoscopic_bg_data_uri() -> str:
    """Return a URL-encoded data:image/svg+xml URI for the dermoscopic watermark pattern."""
    svg = _build_dermoscopic_watermark_svg()
    return f"data:image/svg+xml;charset=utf-8,{quote(svg, safe='')}"


def get_dermalyx_logo_svg(size: int = 58, aria_label: str = "Dermälyx Logo") -> str:
    """Return a crisp, hospital-grade inline SVG emblem for Dermälyx.

    Visual elements:
    - Circular polarized dermoscopic optical lens
    - Outer millimeter calibration ticks (36 precision ticks)
    - Crisp aperture / crosshair blades
    - Subtle interconnected neural nodes inside the optical core
    - Medical navy (#0B1B3D) -> surgical teal (#0D9488) -> diagnostic cyan (#06B6D4) gradient
    """
    cx, cy = 44.0, 44.0
    ticks: list[str] = []
    for deg in range(0, 360, 10):
        rad = math.radians(deg)
        is_cardinal = deg % 90 == 0
        is_major = deg % 30 == 0
        r_in = 35.8 if is_cardinal else (37.2 if is_major else 38.4)
        r_out = 41.6
        x1 = cx + r_in * math.cos(rad)
        y1 = cy + r_in * math.sin(rad)
        x2 = cx + r_out * math.cos(rad)
        y2 = cy + r_out * math.sin(rad)
        stroke = "#0B1B3D" if is_cardinal else ("#0D9488" if is_major else "#64748B")
        width = "1.7" if is_cardinal else ("1.25" if is_major else "0.9")
        opacity = "0.95" if is_cardinal else ("0.85" if is_major else "0.55")
        ticks.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" stroke-opacity="{opacity}"/>'
        )

    safe_label = html.escape(aria_label, quote=True)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 88 88" role="img" aria-label="{safe_label}" class="dermalyx-logo-svg">
  <defs>
    <linearGradient id="dermalyx-brand-grad" x1="10%" y1="10%" x2="90%" y2="90%">
      <stop offset="0%" stop-color="#0B1B3D"/>
      <stop offset="56%" stop-color="#0D9488"/>
      <stop offset="100%" stop-color="#06B6D4"/>
    </linearGradient>
    <linearGradient id="dermalyx-blade-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0B1B3D" stop-opacity="0.88"/>
      <stop offset="100%" stop-color="#0D9488" stop-opacity="0.72"/>
    </linearGradient>
    <radialGradient id="dermalyx-lens-fill" cx="38%" cy="32%" r="68%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="65%" stop-color="#F0FDFA"/>
      <stop offset="100%" stop-color="#E0F2FE"/>
    </radialGradient>
    <linearGradient id="dermalyx-synapse-grad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0D9488"/>
      <stop offset="100%" stop-color="#06B6D4"/>
    </linearGradient>
  </defs>

  <!-- Outer millimeter calibration ticks -->
  <g>{"".join(ticks)}</g>

  <!-- Polarized optical glass housing -->
  <circle cx="44" cy="44" r="32.5" fill="url(#dermalyx-lens-fill)" stroke="url(#dermalyx-brand-grad)" stroke-width="3.1"/>
  <circle cx="44" cy="44" r="27.2" fill="none" stroke="#0D9488" stroke-width="0.9" stroke-opacity="0.32" stroke-dasharray="3 3.5"/>

  <!-- Subtle polarized specular crescent -->
  <path d="M 24.5 28.5 A 24.5 24.5 0 0 1 56.5 21.8" fill="none" stroke="#06B6D4" stroke-width="1.6" stroke-linecap="round" stroke-opacity="0.55"/>

  <!-- Crisp optical aperture / diaphragm blades -->
  <path d="M 44 17.5 C 52.5 18.2 59.5 23.0 63.4 30.2 C 56.2 26.8 50.0 26.4 44 28.2 Z" fill="url(#dermalyx-blade-grad)" opacity="0.22"/>
  <path d="M 70.5 44 C 69.8 52.5 65.0 59.5 57.8 63.4 C 61.2 56.2 61.6 50.0 59.8 44 Z" fill="url(#dermalyx-blade-grad)" opacity="0.22"/>
  <path d="M 44 70.5 C 35.5 69.8 28.5 65.0 24.6 57.8 C 31.8 61.2 38.0 61.6 44 59.8 Z" fill="url(#dermalyx-blade-grad)" opacity="0.22"/>
  <path d="M 17.5 44 C 18.2 35.5 23.0 28.5 30.2 24.6 C 26.8 31.8 26.4 38.0 28.2 44 Z" fill="url(#dermalyx-blade-grad)" opacity="0.22"/>

  <!-- Precision crosshair reticle blades -->
  <g stroke="#0B1B3D" stroke-width="1.45" stroke-linecap="round" stroke-opacity="0.78">
    <line x1="14.5" y1="44" x2="25.5" y2="44"/>
    <line x1="62.5" y1="44" x2="73.5" y2="44"/>
    <line x1="44" y1="14.5" x2="44" y2="25.5"/>
    <line x1="44" y1="62.5" x2="44" y2="73.5"/>
  </g>

  <!-- Central calibrated optical reticle ring -->
  <circle cx="44" cy="44" r="14.2" fill="none" stroke="url(#dermalyx-brand-grad)" stroke-width="1.35" stroke-opacity="0.65"/>

  <!-- Interconnected neural nodes inside the dermoscopic core -->
  <g stroke="url(#dermalyx-synapse-grad)" stroke-width="1.45" stroke-linecap="round" stroke-opacity="0.88">
    <line x1="44" y1="44" x2="34.5" y2="35.5"/>
    <line x1="44" y1="44" x2="54.2" y2="36.2"/>
    <line x1="44" y1="44" x2="53.5" y2="53.2"/>
    <line x1="44" y1="44" x2="34.2" y2="52.5"/>
    <line x1="34.5" y1="35.5" x2="54.2" y2="36.2" stroke-opacity="0.5"/>
    <line x1="54.2" y1="36.2" x2="53.5" y2="53.2" stroke-opacity="0.5"/>
    <line x1="53.5" y1="53.2" x2="34.2" y2="52.5" stroke-opacity="0.5"/>
    <line x1="34.2" y1="52.5" x2="34.5" y2="35.5" stroke-opacity="0.5"/>
  </g>

  <!-- Peripheral neural nodes -->
  <circle cx="34.5" cy="35.5" r="2.7" fill="#0B1B3D"/>
  <circle cx="34.5" cy="35.5" r="1.0" fill="#FFFFFF"/>

  <circle cx="54.2" cy="36.2" r="2.7" fill="#0D9488"/>
  <circle cx="54.2" cy="36.2" r="1.0" fill="#FFFFFF"/>

  <circle cx="53.5" cy="53.2" r="2.7" fill="#06B6D4"/>
  <circle cx="53.5" cy="53.2" r="1.0" fill="#FFFFFF"/>

  <circle cx="34.2" cy="52.5" r="2.5" fill="#0D9488"/>
  <circle cx="34.2" cy="52.5" r="0.9" fill="#FFFFFF"/>

  <!-- Central diagnostic optical-neural focal node -->
  <circle cx="44" cy="44" r="4.3" fill="url(#dermalyx-brand-grad)"/>
  <circle cx="44" cy="44" r="1.7" fill="#FFFFFF"/>
</svg>"""
    return _compact_html(svg)


def get_clinical_theme_css() -> str:
    """Return pure embedded CSS for the Daylight Clinical EHR design system."""
    bg_uri = get_dermoscopic_bg_data_uri()
    return f"""
<style>
:root {{
    --ehr-bg: #F8FAFC;
    --ehr-surface: #FFFFFF;
    --ehr-surface-subtle: #F1F5F9;
    --ehr-navy: #0B1B3D;
    --ehr-text: #0F172A;
    --ehr-text-muted: #475569;
    --ehr-teal: #0D9488;
    --ehr-teal-dark: #0F766E;
    --ehr-teal-soft: #F0FDFA;
    --ehr-cyan: #06B6D4;
    --ehr-border: #E2E8F0;
    --ehr-shadow: 0 6px 20px -6px rgba(11, 27, 61, 0.08);
    --ehr-shadow-sm: 0 2px 10px -4px rgba(11, 27, 61, 0.06);
    --ehr-radius: 15px;
    --ehr-font: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}}

/* Global medical typography stack (offline-safe, zero CDN imports) */
html, body, .stApp {{
    font-family: var(--ehr-font) !important;
    color: var(--ehr-text);
    -webkit-font-smoothing: antialiased;
}}

/* Main Daylight Clinical EHR Canvas + Polarized Glows + Embedded Dermoscopic SVG Watermark */
[data-testid="stAppViewContainer"] {{
    background-color: var(--ehr-bg) !important;
    background-image:
        radial-gradient(circle at 90% 6%, rgba(6, 182, 212, 0.055) 0%, rgba(6, 182, 212, 0.0) 42%),
        radial-gradient(circle at 8% 88%, rgba(13, 148, 136, 0.05) 0%, rgba(13, 148, 136, 0.0) 44%),
        url("{bg_uri}") !important;
    background-size: 100% 100%, 100% 100%, 360px 360px !important;
    background-repeat: no-repeat, no-repeat, repeat !important;
    background-attachment: fixed, fixed, fixed !important;
}}

/* Transparent top header bar — preserves sidebar expand/collapse accessibility */
[data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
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

/* Sidebar — Crisp Clinical White Surface */
[data-testid="stSidebar"] {{
    background-color: var(--ehr-surface) !important;
    border-right: 1px solid var(--ehr-border) !important;
    box-shadow: 4px 0 24px -14px rgba(11, 27, 61, 0.08);
}}

[data-testid="stSidebar"] > div:first-child {{
    background-color: var(--ehr-surface) !important;
}}

[data-testid="stSidebarContent"] {{
    padding-top: 1.25rem !important;
    padding-bottom: 1.75rem !important;
}}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {{
    color: var(--ehr-navy) !important;
    letter-spacing: -0.015em;
    font-weight: 700 !important;
}}

[data-testid="stSidebar"] hr {{
    margin: 0.9rem 0 !important;
    border: none !important;
    border-top: 1px solid var(--ehr-border) !important;
}}

/* Sidebar Language Radio Pill Group */
[data-testid="stSidebar"] [role="radiogroup"] {{
    background: var(--ehr-bg);
    border: 1px solid var(--ehr-border);
    border-radius: 10px;
    padding: 0.25rem 0.45rem;
    gap: 0.5rem;
}}

/* Headings Hierarchy */
h1, h2, h3, h4 {{
    color: var(--ehr-navy);
    font-family: var(--ehr-font) !important;
    letter-spacing: -0.018em;
}}

/* Dermälyx Brand Header Card */
.dermalyx-header-card {{
    position: relative;
    overflow: hidden;
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-radius: 16px;
    box-shadow: var(--ehr-shadow);
    padding: 1.15rem 1.5rem;
    margin-bottom: 1.15rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    flex-wrap: wrap;
}}

.dermalyx-header-card::before {{
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3.5px;
    background: linear-gradient(90deg, #0B1B3D 0%, #0D9488 58%, #06B6D4 100%);
}}

.dermalyx-brand-left {{
    display: flex;
    align-items: center;
    gap: 1rem;
    min-width: 0;
}}

.dermalyx-logo-wrap {{
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 64px;
    height: 64px;
    border-radius: 14px;
    background: linear-gradient(145deg, #FFFFFF 0%, #F0FDFA 100%);
    border: 1px solid #E2E8F0;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9), 0 4px 12px -6px rgba(11, 27, 61, 0.14);
}}

.dermalyx-logo-svg {{
    display: block;
}}

.dermalyx-brand-copy {{
    display: flex;
    flex-direction: column;
    gap: 0.22rem;
    min-width: 0;
}}

.dermalyx-wordmark {{
    margin: 0;
    padding: 0;
    font-size: 1.78rem;
    line-height: 1.12;
    font-weight: 800;
    letter-spacing: -0.028em;
    color: var(--ehr-navy);
}}

.dermalyx-wordmark .dermalyx-accent {{
    color: var(--ehr-teal);
}}

.dermalyx-subtitle {{
    margin: 0;
    font-size: 0.93rem;
    line-height: 1.38;
    font-weight: 500;
    color: var(--ehr-text-muted);
}}

.dermalyx-brand-right {{
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
}}

.dermalyx-cds-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.4rem 0.8rem;
    border-radius: 999px;
    background: var(--ehr-teal-soft);
    border: 1px solid #CCFBF1;
    color: var(--ehr-teal-dark);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    white-space: nowrap;
}}

.dermalyx-cds-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ehr-teal);
    box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.18);
    flex: 0 0 auto;
}}

@media (max-width: 768px) {{
    .dermalyx-header-card {{
        padding: 1rem 1.1rem;
        gap: 0.85rem;
    }}
    .dermalyx-logo-wrap {{
        width: 52px;
        height: 52px;
    }}
    .dermalyx-logo-svg {{
        width: 46px;
        height: 46px;
    }}
    .dermalyx-wordmark {{
        font-size: 1.45rem;
    }}
    .dermalyx-cds-badge {{
        white-space: normal;
    }}
}}

/* Reusable Clinical Cards & Primary Diagnostic Panels */
.clinical-card {{
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-radius: var(--ehr-radius);
    box-shadow: var(--ehr-shadow);
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}}

.clinical-card-primary {{
    position: relative;
    overflow: hidden;
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-top: 3px solid var(--ehr-teal);
    border-radius: var(--ehr-radius);
    box-shadow: var(--ehr-shadow);
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}}

/* Streamlit Native Bordered Containers & Expanders styled as EHR Cards */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--ehr-surface) !important;
    border: 1px solid var(--ehr-border) !important;
    border-radius: var(--ehr-radius) !important;
    box-shadow: var(--ehr-shadow) !important;
}}

[data-testid="stExpander"] {{
    background: var(--ehr-surface) !important;
    border: 1px solid var(--ehr-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--ehr-shadow-sm);
    overflow: hidden;
}}

[data-testid="stExpander"] summary {{
    font-weight: 600 !important;
    color: var(--ehr-navy) !important;
}}

/* Modern EHR Navigation Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-radius: 14px;
    padding: 0.35rem 0.5rem;
    gap: 0.35rem;
    box-shadow: var(--ehr-shadow-sm);
    margin-bottom: 1.15rem;
    overflow-x: auto;
    flex-wrap: nowrap;
}}

[data-testid="stTabs"] [data-baseweb="tab"] {{
    height: auto !important;
    padding: 0.58rem 1.05rem !important;
    border-radius: 10px !important;
    color: var(--ehr-text-muted) !important;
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
    background-color: var(--ehr-bg) !important;
    color: var(--ehr-navy) !important;
}}

[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {{
    background-color: var(--ehr-teal-soft) !important;
    color: var(--ehr-navy) !important;
    border-bottom: 2.5px solid var(--ehr-teal) !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    display: none !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* Clinical Action Buttons (Medical Navy / Surgical Teal) */
.stButton > button,
.stDownloadButton > button {{
    font-family: var(--ehr-font) !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 0.52rem 1.1rem !important;
    border: 1px solid var(--ehr-border) !important;
    background-color: var(--ehr-surface) !important;
    color: var(--ehr-navy) !important;
    box-shadow: 0 2px 6px -2px rgba(11, 27, 61, 0.08);
    transition: all 0.16s ease !important;
}}

.stButton > button p,
.stDownloadButton > button p {{
    color: inherit !important;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
    border-color: var(--ehr-teal) !important;
    color: var(--ehr-teal-dark) !important;
    background-color: var(--ehr-teal-soft) !important;
    transform: translateY(-1px);
}}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible {{
    outline: 2px solid var(--ehr-teal) !important;
    outline-offset: 2px !important;
}}

.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"],
.stDownloadButton > button[data-testid="baseButton-primary"],
.stDownloadButton > button[data-testid="stBaseButton-primary"] {{
    background: linear-gradient(135deg, #0B1B3D 0%, #0D9488 100%) !important;
    border: 1px solid #0B1B3D !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 16px -6px rgba(11, 27, 61, 0.32);
}}

.stButton > button[kind="primary"] p,
.stButton > button[data-testid="baseButton-primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] p,
.stDownloadButton > button[kind="primary"] p,
.stDownloadButton > button[data-testid="baseButton-primary"] p,
.stDownloadButton > button[data-testid="stBaseButton-primary"] p {{
    color: #FFFFFF !important;
}}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stDownloadButton > button[data-testid="baseButton-primary"]:hover,
.stDownloadButton > button[data-testid="stBaseButton-primary"]:hover {{
    background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
    border-color: #0F766E !important;
    color: #FFFFFF !important;
    box-shadow: 0 8px 20px -6px rgba(13, 148, 136, 0.38);
}}

/* Alert / Clinical Notice Cards */
[data-testid="stAlert"] {{
    border-radius: 14px !important;
    border-width: 1px !important;
    box-shadow: var(--ehr-shadow-sm);
}}

/* File Uploader Dropzone */
[data-testid="stFileUploaderDropzone"] {{
    background: var(--ehr-bg) !important;
    border: 1.5px dashed #CBD5E1 !important;
    border-radius: 12px !important;
    transition: border-color 0.16s ease, background-color 0.16s ease;
}}

[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: var(--ehr-teal) !important;
    background: var(--ehr-teal-soft) !important;
}}

/* Progress Bars */
[data-testid="stProgressBar"] > div > div {{
    background-color: #E2E8F0 !important;
    border-radius: 999px !important;
}}

[data-testid="stProgressBar"] > div > div > div {{
    background: linear-gradient(90deg, #0B1B3D 0%, #0D9488 65%, #06B6D4 100%) !important;
    border-radius: 999px !important;
}}

/* Clinical Tables */
[data-testid="stTable"] table {{
    background: var(--ehr-surface) !important;
    border-radius: 12px !important;
    overflow: hidden;
    border: 1px solid var(--ehr-border) !important;
    box-shadow: var(--ehr-shadow-sm);
}}

[data-testid="stTable"] thead tr th {{
    background: var(--ehr-bg) !important;
    color: var(--ehr-navy) !important;
    font-weight: 700 !important;
    border-bottom: 1px solid var(--ehr-border) !important;
}}

/* Clean Image Framing */
[data-testid="stImage"] img {{
    border-radius: 12px;
    border: 1px solid var(--ehr-border);
    box-shadow: var(--ehr-shadow-sm);
}}

/* ==========================================================================
   SESSION 3: DAYLIGHT CLINICAL EHR STUDIO, LIBRARY & DIAGNOSTIC COMPONENTS
   ========================================================================== */

/* 1. Dermoscopic Viewport Card */
.derm-viewport-card {{
    position: relative;
    overflow: hidden;
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-top: 3px solid var(--ehr-teal);
    border-radius: var(--ehr-radius);
    box-shadow: var(--ehr-shadow);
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
    color: var(--ehr-navy);
    letter-spacing: -0.01em;
}}

.derm-viewport-title svg {{
    color: var(--ehr-teal);
    flex: 0 0 auto;
}}

.derm-viewport-badge {{
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    background: var(--ehr-teal-soft);
    border: 1px solid #CCFBF1;
    color: var(--ehr-teal-dark);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}}

.derm-viewport-frame {{
    position: relative;
    background: #0F172A;
    border-radius: 12px;
    padding: 0.9rem;
    border: 1px solid #1E293B;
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
    border-color: rgba(13, 148, 136, 0.78);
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
    background: var(--ehr-bg);
    border: 1px solid var(--ehr-border);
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
    color: var(--ehr-text-muted);
}}

.derm-meta-val {{
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--ehr-navy);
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
    box-shadow: var(--ehr-shadow-sm);
    border: 1px solid var(--ehr-border);
    border-left-width: 4px;
}}

.triage-red {{
    background: #FEF2F2;
    border-color: #FECACA;
    border-left-color: #DC2626;
    color: #7F1D1D;
}}

.triage-green {{
    background: #ECFDF5;
    border-color: #A7F3D0;
    border-left-color: #059669;
    color: #064E3B;
}}

.triage-orange {{
    background: #FFFBEB;
    border-color: #FDE68A;
    border-left-color: #D97706;
    color: #78350F;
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

.triage-red .triage-icon-wrap {{ color: #DC2626; }}
.triage-green .triage-icon-wrap {{ color: #059669; }}
.triage-orange .triage-icon-wrap {{ color: #D97706; }}

.triage-kicker {{
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    opacity: 0.85;
    margin-bottom: 0.1rem;
}}

.triage-title {{
    font-size: 1.02rem;
    font-weight: 800;
    line-height: 1.25;
    letter-spacing: -0.012em;
}}

.triage-red .triage-title {{ color: #991B1B; }}
.triage-green .triage-title {{ color: #065F46; }}
.triage-orange .triage-title {{ color: #92400E; }}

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
    background: #FEE2E2;
    border: 1px solid #FCA5A5;
    color: #991B1B;
}}

.triage-green .triage-pill {{
    background: #D1FAE5;
    border: 1px solid #6EE7B7;
    color: #065F46;
}}

.triage-orange .triage-pill {{
    background: #FEF3C7;
    border: 1px solid #FCD34D;
    color: #92400E;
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
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-radius: 14px;
    padding: 0.88rem 0.95rem;
    box-shadow: var(--ehr-shadow-sm);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 0.25rem;
    min-width: 0;
}}

.kpi-card-danger {{
    border-color: #FECACA;
    background: linear-gradient(180deg, #FFFFFF 0%, #FEF2F2 100%);
}}

.kpi-card-safe {{
    border-color: #CCFBF1;
    background: linear-gradient(180deg, #FFFFFF 0%, #F0FDFA 100%);
}}

.kpi-label {{
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: var(--ehr-text-muted);
}}

.kpi-value {{
    font-size: 1.38rem;
    font-weight: 800;
    line-height: 1.18;
    color: var(--ehr-navy);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}}

.kpi-card-danger .kpi-value {{ color: #DC2626; }}
.kpi-card-safe .kpi-value {{ color: #0F766E; }}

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
    background: var(--ehr-navy);
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}}

.kpi-diagnosis {{
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--ehr-navy);
    line-height: 1.25;
}}

.kpi-sub {{
    font-size: 0.74rem;
    color: var(--ehr-text-muted);
    line-height: 1.32;
    font-variant-numeric: tabular-nums;
}}

/* 4. Calibrated 7-Class Probability Distribution Bars */
.prob-card {{
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-radius: var(--ehr-radius);
    box-shadow: var(--ehr-shadow-sm);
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
    color: var(--ehr-navy);
}}

.prob-sub {{
    margin: 0.18rem 0 0 0;
    font-size: 0.78rem;
    color: var(--ehr-text-muted);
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
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
}}

.tier-pill-pre {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
}}

.tier-pill-ben {{
    background: #F0FDFA;
    border: 1px solid #CCFBF1;
    color: #0F766E;
}}

.prob-code {{
    display: inline-flex;
    align-items: center;
    padding: 0.12rem 0.44rem;
    border-radius: 6px;
    background: var(--ehr-surface-subtle);
    border: 1px solid var(--ehr-border);
    color: var(--ehr-navy);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
}}

.prob-name {{
    font-size: 0.86rem;
    font-weight: 600;
    color: var(--ehr-text);
}}

.prob-pct {{
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--ehr-navy);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    flex: 0 0 auto;
}}

.prob-track {{
    width: 100%;
    height: 8px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}}

.prob-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}}

.prob-fill-mal {{
    background: linear-gradient(90deg, #DC2626 0%, #E11D48 100%);
}}

.prob-fill-pre {{
    background: linear-gradient(90deg, #D97706 0%, #F59E0B 100%);
}}

.prob-fill-ben-top {{
    background: linear-gradient(90deg, #0D9488 0%, #06B6D4 100%);
}}

.prob-fill-ben {{
    background: linear-gradient(90deg, #64748B 0%, #0D9488 100%);
}}

/* 5. Refined EHR Clinical Note Card */
.clinical-note-card {{
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-left: 4px solid var(--ehr-teal);
    border-radius: 14px;
    box-shadow: var(--ehr-shadow-sm);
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
    border-bottom: 1px solid var(--ehr-surface-subtle);
    flex-wrap: wrap;
}}

.clinical-note-title-wrap {{
    display: inline-flex;
    align-items: center;
    gap: 0.48rem;
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--ehr-navy);
}}

.clinical-note-title-wrap svg {{
    color: var(--ehr-teal);
    flex: 0 0 auto;
}}

.clinical-note-badge {{
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    background: var(--ehr-bg);
    border: 1px solid var(--ehr-border);
    color: var(--ehr-text-muted);
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}}

.clinical-note-body {{
    margin: 0;
    font-size: 0.95rem;
    line-height: 1.65;
    color: #1E293B;
}}

/* 6. Empty Studio Guidance Card */
.empty-studio-card {{
    background: var(--ehr-surface);
    border: 1.5px dashed #CBD5E1;
    border-radius: 16px;
    box-shadow: var(--ehr-shadow-sm);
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
    background: var(--ehr-teal-soft);
    border: 1px solid #CCFBF1;
    color: var(--ehr-teal);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.2rem;
}}

.empty-studio-title {{
    margin: 0;
    font-size: 1.15rem;
    font-weight: 800;
    color: var(--ehr-navy);
    letter-spacing: -0.015em;
}}

.empty-studio-text {{
    margin: 0;
    max-width: 560px;
    font-size: 0.94rem;
    line-height: 1.55;
    color: var(--ehr-text);
}}

.empty-studio-hint {{
    margin: 0.15rem 0 0 0;
    font-size: 0.79rem;
    color: var(--ehr-text-muted);
}}

/* 7. Skin Lesion Library Taxonomy Cards */
.taxonomy-tier-banner {{
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin: 1.15rem 0 0.85rem 0;
    border: 1px solid var(--ehr-border);
    border-left-width: 4px;
    box-shadow: var(--ehr-shadow-sm);
}}

.taxonomy-tier-red {{
    background: #FEF2F2;
    border-color: #FECACA;
    border-left-color: #DC2626;
}}

.taxonomy-tier-orange {{
    background: #FFFBEB;
    border-color: #FDE68A;
    border-left-color: #D97706;
}}

.taxonomy-tier-green {{
    background: #ECFDF5;
    border-color: #A7F3D0;
    border-left-color: #059669;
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
    background: #FEE2E2;
    color: #991B1B;
}}

.taxonomy-tier-orange .taxonomy-tier-badge {{
    background: #FEF3C7;
    color: #92400E;
}}

.taxonomy-tier-green .taxonomy-tier-badge {{
    background: #D1FAE5;
    color: #065F46;
}}

.taxonomy-tier-title {{
    font-size: 1.02rem;
    font-weight: 800;
    color: var(--ehr-navy);
}}

.taxonomy-tier-desc {{
    margin: 0;
    font-size: 0.88rem;
    line-height: 1.5;
    color: #334155;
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
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-top-width: 3.5px;
    border-radius: 14px;
    box-shadow: var(--ehr-shadow-sm);
    padding: 1rem 1.05rem;
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
    height: 100%;
    box-sizing: border-box;
}}

.taxonomy-card-mal {{ border-top-color: #DC2626; }}
.taxonomy-card-pre {{ border-top-color: #D97706; }}
.taxonomy-card-ben {{ border-top-color: #0D9488; }}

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
    background: var(--ehr-navy);
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 800;
    letter-spacing: 0.04em;
}}

.taxonomy-dx {{
    margin: 0.15rem 0 0 0;
    font-size: 0.98rem;
    font-weight: 800;
    color: var(--ehr-navy);
    line-height: 1.25;
}}

.taxonomy-sub {{
    font-size: 0.8rem;
    font-weight: 700;
    color: var(--ehr-teal-dark);
}}

.taxonomy-card-mal .taxonomy-sub {{ color: #991B1B; }}
.taxonomy-card-pre .taxonomy-sub {{ color: #92400E; }}

.taxonomy-desc {{
    margin: 0;
    font-size: 0.83rem;
    line-height: 1.5;
    color: var(--ehr-text-muted);
}}

/* 8. Admin Tab 3 Diagnostic KPI Cards */
.admin-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.6rem 0 1rem 0;
}}

.admin-kpi-card {{
    background: var(--ehr-surface);
    border: 1px solid var(--ehr-border);
    border-top: 3px solid var(--ehr-teal);
    border-radius: 14px;
    box-shadow: var(--ehr-shadow-sm);
    padding: 0.95rem 1.15rem;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
}}

.admin-kpi-pass {{ border-top-color: #059669; }}
.admin-kpi-fail {{ border-top-color: #DC2626; }}

.admin-kpi-label {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: var(--ehr-text-muted);
}}

.admin-kpi-value {{
    font-size: 1.22rem;
    font-weight: 800;
    color: var(--ehr-navy);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.015em;
}}

.admin-kpi-pass .admin-kpi-value {{ color: #065F46; }}
.admin-kpi-fail .admin-kpi-value {{ color: #991B1B; }}

.admin-kpi-sub {{
    font-size: 0.77rem;
    color: var(--ehr-text-muted);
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


def inject_clinical_theme() -> None:
    """Inject the Daylight Clinical EHR CSS and dermoscopic SVG background into Streamlit."""
    st.markdown(get_clinical_theme_css(), unsafe_allow_html=True)


def render_brand_header(lang: str = "en") -> None:
    """Render the responsive Dermälyx top clinical header card with inline SVG logo."""
    brand_name = t("brand_name", lang)
    subtitle = html.escape(t("brand_subtitle", lang))
    badge_text = html.escape(t("brand_nondiagnostic_badge", lang))
    logo_alt = t("brand_logo_alt", lang)
    logo_svg = get_dermalyx_logo_svg(size=56, aria_label=logo_alt)

    # Preserve exact "Dermälyx" wordmark while subtly accenting the signature "ä"
    escaped_brand = html.escape(brand_name)
    if "ä" in escaped_brand:
        prefix, suffix = escaped_brand.split("ä", 1)
        wordmark_html = f'{prefix}<span class="dermalyx-accent">ä</span>{suffix}'
    else:
        wordmark_html = escaped_brand

    header_html = f"""
<header class="dermalyx-header-card" role="banner">
  <div class="dermalyx-brand-left">
    <div class="dermalyx-logo-wrap">
      {logo_svg}
    </div>
    <div class="dermalyx-brand-copy">
      <h1 class="dermalyx-wordmark">{wordmark_html}</h1>
      <p class="dermalyx-subtitle">{subtitle}</p>
    </div>
  </div>
  <div class="dermalyx-brand-right">
    <span class="dermalyx-cds-badge">
      <span class="dermalyx-cds-dot" aria-hidden="true"></span>
      <span>{badge_text}</span>
    </span>
  </div>
</header>
"""
    st.markdown(_compact_html(header_html), unsafe_allow_html=True)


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
