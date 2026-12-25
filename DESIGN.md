# NAGS Design System
## Current browser design

The public site pairs the NAGS knight with the engine's full name, Neuro-Adaptive Graph Search. Keep the primary Play now action and the playable daily puzzle one tap away. The daily contract shows its actual objective and a piece associated with the challenge.

- Use `web/kit.css` for shared colours, Archivo typography, masthead and board. Near-black surfaces (#080a09) and lime actions (#bbff38) surround a quieter grey-green board.
- On wide screens the headline and knight share a row. Stack the actions above the knight on phones. Keep the daily puzzle and its feedback together.
- The static knight in `web/knight.webp` is original generated artwork. The optional canvas in `web/projection.js` samples its contours. Motion pauses offscreen and starts disabled for reduced motion. Keep all controls usable independently of the effects.
- Play, Puzzles and Contracts share the navigation and palette. Keep decorative animation away from board input and use the live game state for status and analysis.
- The admin panel (`web/admin.html`) uses the same type, near-black surfaces and lime for a denser dashboard. Each view opens with its main number as the headline. Lime is the current period, grey the one before, amber anything waiting for a decision and red a harmful action. Won, drawn and lost are lime, grey and violet everywhere. The chart colours in `web/admin.css` were checked together for colour-blind separation, so change them together.

See `PRODUCT.md` for gameplay and accessibility requirements. The earlier concept below is retained for reference only.

## Archived concept · After Hours

**Version:** 1.0  
**Date:** 12 December 2026  
**Scope:** Browser homepage. Play, Puzzles and Contracts inherit this direction after the homepage is approved.

This document supersedes the green vinyl and cobalt Fork visual directions. It governs presentation and interaction. `PRODUCT.md` remains the source of truth for features and behaviour.

![NAGS After Hours homepage: oversized Play, Puzzles and Contracts navigation, the Beat the machine headline, a vermilion Play now button, and a ceramic chess set on a live daily puzzle board.](docs/design/NAGS-After-Hours-Play-First.png)

**Visual reference:** `NAGS-After-Hours-Play-First.png`. Store the supplied image at the path above when adding this document at the repository root. The mockup defines the composition, materials and hierarchy. The puzzle position, turn, move markers and Contract in it are illustrative. The site renders real data and retains Hint, even though it is missing from the image.

## 1. Design intent

NAGS should feel like opening a beautifully made chess set and being invited to play. The live board is the visual centrepiece. The vermilion **Play now** button is the strongest action. **Play, Puzzles and Contracts** are prominent destinations, not small utility links. The dark plum backdrop, warm ceramics and disciplined typography make the experience feel tactile and considered without making it harder to use.

Keep the interface quiet around those elements. Do not add a second hero image, repeated mode links in the first viewport, glass effects, neon borders, decorative chess pieces or motion that blocks input.

## 2. Homepage layout

### Desktop

| Region | Required content and order |
| --- | --- |
| Masthead | NAGS wordmark at left; **Play**, **Puzzles**, **Contracts** spread across the remaining width. Fine rule below. Play gets a short vermilion emphasis mark on the homepage; use `aria-current` only on the actual current destination. |
| Hero, left | **Beat the machine.** → “A game against NAGS. No sign-up.” → **Play now →** → ruled row linking to **Today’s Contract** and its current objective. |
| Hero, right | **Daily Puzzle** and actual side to move above the board → complete live board → **Hint** and move feedback immediately below. |

At a 1440px viewport, start with 48px page gutters, an approximately 80px masthead, and a roughly 42:58 split with a 48–64px gap. Keep the text grouped near the board’s vertical centre. Give the board roughly 560–660px on a normal desktop and scale it within its column without changing its aspect ratio. The large wordmark and mode links in the reference set the hierarchy; do not reproduce their size mechanically if it causes wrapping. Start with 28–36px semibold mode links and an 80–104px, tight two-line headline. Use a broad, single vermilion button, approximately 340–440px wide and 64–80px tall. Its arrow belongs at the far right. Leave a quiet margin below the board rather than a duplicate navigation row.

### Mobile

Order: compact wordmark → visible **Play · Puzzles · Contracts** row → headline → supporting sentence → full-width **Play now** → daily Contract → puzzle label and turn → complete board → Hint and feedback.

Start with 16px gutters, 16–18px mode labels, a 36–44px headline and a 48–56px button. Keep all three destinations visible without a menu. At 375×667 and 390×844 at default text size, aim to show all 64 squares, the turn, the Contract objective and Play now in the first viewport. Trim spacing and wrap the headline deliberately before making the board smaller. At smaller widths, zoom or larger text, let the page scroll; never clip the board or hide controls to satisfy a screenshot. Visual, document and keyboard focus order must agree.

## 3. Visual system

| Token | Value | Use |
| --- | --- | --- |
| Canvas | `#160F14` | Near-black plum page background |
| Primary text | `#F3E8D7` | Warm ivory copy and headings |
| Secondary text | `#C8B8B0` | Supporting copy, labels and coordinates |
| Action | `#FF634A` | Play now fill; limited selection and navigation accents |
| On action | `#160F14` | Button text and arrow |
| Light square | `#DBCCB4` | Matte bone starting colour |
| Dark square | `#503B43` | Smoked plum starting colour |

Use a strong, compact grotesk for navigation and the headline; a restrained serif wordmark and italic turn label can carry the reference’s editorial character. Keep body and control text highly readable. Prefer self-hosted, licensed type and resilient fallbacks. Use an 8px spacing rhythm, hairline dividers and square or nearly square corners. No gradient or texture should sit over text. Treat board colours as starting values; adjust them against the selected piece assets and test rather than blindly sampling the mockup.

### Board and pieces

- Keep the board square, flat and readable. Use a single licensed or original Staunton-style set: twelve separate piece assets with a consistent angle, scale and light direction. White should feel like porcelain, black like satin ceramic. Use subtle shading, but choose recognisable silhouettes over photographic detail at phone size.
- Render pieces, coordinates, highlights and targets separately using the existing live board. Do not ship the mockup as a board background or bake in a position. Keep graphics light; no video or WebGL is needed.
- Show selection with corner brackets, empty legal destinations with dots, and captures with rings. Distinguish the last move, check and keyboard focus independently. Do not rely on colour alone. Test both piece colours on both square colours.

## 4. Actions and states

- **Play now** opens the existing default casual game in one tap or click. No modal, difficulty picker or sign-in gate before the board. The masthead’s **Play** is navigation; the primary button starts the game.
- **Puzzles** opens the puzzle library. **Contracts** opens the Contract destination. The daily Contract row links to the real objective. An example is “Promote a pawn, then win.” Never present the daily puzzle as Contract progress.
- The homepage puzzle shows the correct side to move and is playable by touch and keyboard. Apply its real setup move and enable input as soon as ready. If the setup animates, respect reduced-motion settings and do not hold input for presentation.
- Put loading, wrong-move, solved and unavailable feedback near the board without shifting its footprint. Keep Hint available where appropriate. After a solve, show “Puzzle solved” and a clear next action. Announce feedback and turn changes without stealing focus.
- Verify text and control contrast, conspicuous keyboard focus and comfortable touch targets. Aim for 44px touch targets on freestanding controls; keep board squares as large as the device allows.

## 5. Implementation and review gate

Use the existing web stack and preserve direct routes under `/NAGS/`. Keep the full engine off the homepage. Do not change chess rules, bot levels, game review, ratings, leaderboard/admin behaviour, saved puzzle progress or Contract scoring. Align relevant `.impeccable` guidance with this document rather than leaving competing visual rules.

Before requesting approval:

- [ ] Capture actual browser screenshots at 1440×900, 390×844 and 375×667, with the same puzzle and objective wherever possible. Show the first viewport and include selected-piece and solved states.
- [ ] Confirm the masthead reads clearly at a glance and Play now is the unmistakable first action. Verify it opens a casual game in one step. Verify Puzzles, Contracts and the daily Contract link.
- [ ] Play a real puzzle move by touch and keyboard. Check focus order, reduced motion, wrong move → quick Retry, Reveal not counting as solved, and solved progress surviving reload.
- [ ] Check for overflow with zoom or larger text and for visual or input regressions in related routes. Report which browser and web tests actually ran.

The first deliverable is the working homepage preview, not a wider reskin. Wait for visual approval before rolling the system out to Play, Puzzles and Contracts or releasing anything.
