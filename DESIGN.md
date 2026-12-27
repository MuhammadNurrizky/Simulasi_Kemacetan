---
name: DSS Arus Lalu Lintas
description: Night Corridor instrument console for hourly traffic saturation (DJ) prediction.
colors:
  bg-night: "#060a0e"
  panel-smoked: "rgba(8,13,18,0.72)"
  panel-solid: "rgba(10,16,22,0.86)"
  ink-offwhite: "#eef2f6"
  muted-steel: "#91a0ae"
  amber-headlight: "#ffc247"
  mint-safe: "#3ddc97"
  rose-jenuh: "#ff5a5f"
  hairline: "rgba(255,255,255,0.09)"
typography:
  display:
    fontFamily: "Barlow Condensed, Barlow, sans-serif"
    fontSize: "2.5rem"
    fontWeight: 700
    lineHeight: 1.02
    letterSpacing: "-0.01em"
  headline:
    fontFamily: "Barlow Condensed, Barlow, sans-serif"
    fontSize: "1.25rem"
    fontWeight: 700
    lineHeight: 1.1
  body:
    fontFamily: "Barlow, sans-serif"
    fontSize: "0.92rem"
    fontWeight: 500
    lineHeight: 1.55
  label:
    fontFamily: "Barlow, sans-serif"
    fontSize: "0.72rem"
    fontWeight: 600
    letterSpacing: "0.07em"
  metric:
    fontFamily: "Barlow Condensed, Barlow, sans-serif"
    fontSize: "3.6rem"
    fontWeight: 700
    lineHeight: 1
rounded:
  sm: "10px"
  md: "14px"
  lg: "18px"
  pill: "999px"
spacing:
  xs: "6px"
  sm: "12px"
  md: "18px"
  lg: "24px"
components:
  button-primary:
    backgroundColor: "{colors.amber-headlight}"
    textColor: "{colors.bg-night}"
    rounded: "{rounded.sm}"
    padding: "0 16px"
    height: "46px"
---
# Design System: DSS Arus Lalu Lintas

## Overview

**Creative North Star: "Night Corridor Console"**

The interface sits like a traffic control console cantilevered over the real night-corridor photograph: the street photograph is the ground, the panels are smoked glass, and headlight amber is the only signal color. It is an Operate surface, so familiarity and scan speed win over decoration; the boldness lives in the material (the photograph showing through the gaps between panels) and in the left-rail prediction console that answers the user in one panel.

**Key Characteristics:**
- Full-bleed night photograph as page ground, smoked-glass panels floating over it.
- Amber accent reserved for action and data emphasis; mint and rose are semantic only.
- Condensed numerals for DJ and time windows; Barlow for all labels and prose.
- Flat translucent panels with hairline borders, no hard drop shadows beyond ambient ones.

## Colors

A restrained dark palette grown from the photograph: asphalt night, headlight amber, and two semantic status colors.

### Primary
- **Amber Headlight** (#ffc247): primary action (Prediksi DJ), active tab highlight, Arah_Cawang series, prediction sentence emphasis.

### Secondary
- **Mint Safe** (#3ddc97): Tidak Jenuh status, Arah_Slipi series, safe end of the gauge.
- **Rose Jenuh** (#ff5a5f): Jenuh status, threshold line at 0.85, danger end of the gauge.

### Neutral
- **Asphalt Night** (#060a0e): page base beneath the photograph and scrim.
- **Smoked Glass** (rgba(8,13,18,0.72)): all panels (top bar, form, tiles, charts).
- **Off-white Ink** (#eef2f6): primary text and numbers.
- **Muted Steel** (#91a0ae): labels, captions, axis ticks, secondary notes.
- **Hairline** (rgba(255,255,255,0.09)): single 1px borders on every panel and input.

**The One Signal Rule.** Amber never decorates: it marks the next action, the selected tab, or the Cawang data series. Everything else is neutral or semantic.

## Typography

**Display Font:** Barlow Condensed (with Barlow, sans-serif fallback)
**Body Font:** Barlow (with sans-serif fallback)
**Label Font:** Barlow, uppercase tracked labels only for tile headers and small categories

**Character:** utilitarian wayfinding signage — condensed numerals read like road-count readouts, Barlow body keeps the dense dashboard calm and legible.

### Hierarchy
- **Metric** (700, 3.6rem, 1): the big DJ prediction value; 1.95rem in stat tiles.
- **Display** (700, 2.5rem, 1.02): dashboard title; 2rem for the rail heading.
- **Headline** (700, 1.25rem, 1.1): detail-box headings.
- **Body** (500, 0.92rem, 1.55): captions, notes, prediction sentence; max ~68ch.
- **Label** (600, 0.72rem, 0.07em, uppercase): tile labels and small category headers.

### Named Rules
**The Condensed Data Rule.** Big numbers and titles use Barlow Condensed; never set paragraphs, labels, or UI controls in the condensed face.

## Layout

Two-column instrument grid inside a 1480px max container: a 0.9fr prediction rail at left and a 2.5fr statistics dashboard at right, separated by a generous gutter that lets the photograph show through. The top bar spans both columns at 64px. Tiles form a 4-up grid (2-up under 900px). At mobile widths the columns stack: rail first, dashboard after.

## Elevation & Depth

Depth comes from translucency and scrim layering, not from colored shadows. Panels are smoked glass at 72–86% opacity with a hairline border and one soft ambient shadow (`0 22px 50px rgba(0,0,0,.35)`). The photo carries the scene's depth; UI depth is subtle and disappears into the dark.

## Shapes

Soft instrument corners: 18px for major panels and form container, 14px for tiles and detail boxes, 10px for inputs, buttons, and pills. All controls share the same rounded rectangle vocabulary; pills are fully round only for status chips.

## Components

### Buttons
- **Shape:** 10px radius, full-width in the prediction rail, 46px tall.
- **Primary:** Amber fill, near-black text, bold Barlow; soft amber ambient shadow.
- **Hover:** lighter amber (#ffd166), 1px lift.

### Inputs / Fields
- **Style:** translucent white fill (5%), 1px hairline border, 10px radius, 42px min height, off-white text.
- **Focus:** 2px amber outline with 2px offset, visible on all controls.

### Cards / Containers
- **Smoked panel:** 18px radius, `rgba(8,13,18,.72)`, hairline border, backdrop blur 12–14px.
- **Result panel:** slightly more opaque (`rgba(10,16,22,.86)`) so the DJ number dominates the rail.

### Tiles
- **Style:** 14px radius, label in tracked uppercase, 1.95rem condensed value, one muted note line.

### Tabs
- **Style:** transparent tabs, muted inactive, off-white active with 2px amber underline; no pill background at rest.

### DJ Gauge (signature)
A thin 9px track scrolling mint→amber→rose with a white vertical marker at `DJ × 100%`, scale labels 0,00 / Jenuh 0,85 / 1,00 under it. Always paired with the numeric DJ value and status pill.

## Do's and Don'ts

### Do:
- **Do** keep the photograph visible between panels; the ground is part of the material.
- **Do** use amber only for action, active tab, and Cawang series.
- **Do** show the threshold 0.85 line on every DJ trend chart in rose dashed.
- **Do** state time windows in 24-hour WIB notation (`10:00–15:00`).

### Don't:
- **Don't** introduce additional chart hues beyond amber, mint, rose, and neutral ink.
- **Don't** use white card surfaces or light backgrounds; this is a night console.
- **Don't** put raw data tables in the main prediction rail.
- **Don't** use emoji as icons or add eyebrow kickers above titles.
