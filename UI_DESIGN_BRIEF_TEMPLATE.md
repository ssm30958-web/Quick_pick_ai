# UI Design Brief — QuickPick AI / Smart Produce AI

Fill this in and send it back. Anything you leave blank I'll decide sensibly.

---

## 1. WHERE TO BUILD IT
Check all that apply:
- [ ] Standalone HTML web UI — `web_frontend/` + `web_api.py` (port 8503)
- [ ] Desktop Streamlit dashboard — `dashboard.py` (port 8502)
- [ ] Phone Streamlit dashboard — `dashboard_phone.py` (port 8501)
- [ ] All three (same visual style across them)

## 2. DEVICES / SCREEN SIZES
- Desktop: ____________________ (e.g. 1440px wide, sidebar + main area)
- Phone: ____________________ (e.g. 390px wide, single column)
- Orientation / special case: ____________________

## 3. STYLE & MOOD
- Theme:  [ ] Dark   [ ] Light   [ ] Both (toggle)
- Primary colour: ____________________ (e.g. #10B981 green)
- Accent colour: ____________________ (e.g. #FF6E4A orange)
- Background: ____________________ (e.g. deep navy #0B1020)
- Fonts: ____________________ (e.g. Inter + JetBrains Mono)
- Style keywords (3–5): ____________________
  (e.g. clean, technical, minimal, premium, industrial, playful)
- Anything to AVOID: ____________________

## 4. SCREENS & SECTIONS
List the screens/sections you want, in order:
1. ____________________ (e.g. live camera scanner)
2. ____________________ (e.g. current result card)
3. ____________________ (e.g. session statistics)
4. ____________________ (e.g. sorting bins)
5. ____________________ (e.g. audit/history table)

## 5. DATA TO SHOW
Available from the AI engine — tick what you want visible:
- [ ] Product name        - [ ] Confidence %
- [ ] Colour              - [ ] Size
- [ ] Shape               - [ ] Depth / distance
- [ ] Defect level        - [ ] Defect %
- [ ] Quality grade (A/B/C) - [ ] Quality score /100
- [ ] Market price (₹/kg) - [ ] Estimated profit
- [ ] Sorting bin (B1/B2/B3)
- [ ] Session stats: scanned count, grade-A yield, total value, avg confidence
- [ ] Anything else: ____________________

## 6. INTERACTIONS
- Camera:  [ ] Auto-start   [ ] Start/stop button   [ ] Flip camera
- Scanning: [ ] Continuous live   [ ] Manual capture button
- History: [ ] Live audit table   [ ] Export CSV   [ ] Clear session
- Other: ____________________

## 7. BRANDING
- App name: ____________________ (currently "QuickPick AI")
- Logo / icon: ____________________ (emoji, text, or file)
- Tagline: ____________________

## 8. REFERENCES
- Screenshot / image file: ____________________
- Link: ____________________
- Or describe the look you want: ____________________

## 9. CONSTRAINTS
- Must work offline (no CDN fonts/Tailwind)?  [ ] Yes  [ ] No
- Keep all AI/camera features working?        [ ] Yes (recommended)  [ ] No
- Different port needed? ____________________
- Deadline / priority: ____________________

---

## ONE-LINE VERSION (if you prefer)
> "Build a ______ themed UI for ______ on ______, showing ______ and ______,
> using colours ______ and fonts ______. Keep the AI features working."
