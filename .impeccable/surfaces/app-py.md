---
version: 1
slug: "app-py"
primary_target: "app.py"
related_targets: []
---

# Surface brief — app.py (Operate)

## Scope & visitor
Operate surface: a single Streamlit dashboard for traffic saturation (DJ) prediction plus statistics. User is a planner at a desk in dim evening light; job is to read a risk result and the data pattern behind it; action is the prediction form on the first screen. Copy is Indonesian.

## Audience, job, action, proof
Audience: traffic planners/students. Job: check predicted DJ for a direction/day/hour and understand when congestion actually happens. Action: fill four inputs, press Prediksi DJ (always visible in the first viewport, side rail). Proof: live-computed holdout metrics, hourly/weekday heatmap, operational period readout, model feature importance.

## Chosen direction
Night Corridor / Instrument Panel. The supplied street photograph is the page ground; the UI is a dark instrument panel laid over it. Amber headlight signal is the only accent, red-rose reserved for Jenuh status, teal-green for safe. All surfaces are translucent smoked panels with 1px hairlines; data is drawn in amber/off-white, never in multi-color chart palettes. Signature: a two-column instrument layout — prediction console rail at left, statistics dashboard at right — with the background photo's vanishing-point corridor still visible between panels.

## Direction contract
THESIS: A traffic control console cantilevered over the real night corridor photograph; it refuses the hero-banner-plus-card-grid dashboard and refuses a raw data table dump.
OWN-WORLD: Smoked glass panels (rgba(8,13,18,.72), 1px rgba(255,255,255,.09) hairline, 18px radius), Barlow Condensed for large numerals and headings, Barlow for UI labels, amber #ffc247 as the single accent, rose #ff5a5f for Jenuh, mint #3ddc97 for safe, off-white #eef2f6 text. Charts are Plotly dark with amber/mint series and dashed threshold.
STORY: The visitor first sees the corridor and the prediction console; they enter direction/day/hour/lag and immediately read the DJ result as a status bar in the same panel. Below, tabs reveal when congestion actually occurs (hour x day heatmap, hourly profile, operating window, model confidence) so they can answer "efektif untuk hari/jam kapan".
FIRST VIEWPORT: Full-bleed photo, dark scrim left-to-right; top bar 64px with brand + data range chip + status legend. Left rail 380px: prediction form and result card. Right: dashboard header "Kapan kemacetan terjadi" + 3 stat tiles + heatmap panel starting above the fold. No centered hero, no eyebrow kicker.
FORM: Operate mode, code-led (no image generation in this harness); form position: instrument panel over photographic ground.
seed: none (unavailable)
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
