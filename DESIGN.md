---
name: NAGS
description: A free chess practice site printed on the club roll-up vinyl tournament board.
colors:
  mat: "#1c4b32"
  mat-deep: "#143927"
  mat-shade: "#0e2b1d"
  mat-lift: "#23593c"
  rule: "rgba(243, 239, 226, .14)"
  rule-strong: "rgba(243, 239, 226, .3)"
  print: "#f3efe2"
  print-2: "#c4e0ca"
  print-3: "#a4cbb0"
  buff: "#f1ead5"
  buff-hi: "#faf5e6"
  buff-2: "#e6dcbf"
  buff-rule: "#d3c6a1"
  ink: "#11261a"
  ink-2: "#4a5e50"
  chalk: "#e8c547"
  flag: "#b3321f"
  flag-light: "#ffb4a3"
  signal-ready: "#7fc48f"
  sq-light: "#efe7cf"
  sq-dark: "#4f8a5e"
  grade-best: "#81b64c"
  grade-excellent: "#96bc4b"
  grade-inaccuracy: "#f7c631"
  grade-mistake: "#ffa459"
  grade-blunder: "#fa412d"
typography:
  display:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "clamp(2.75rem, 6.1vw, 5.75rem)"
    fontWeight: 880
    lineHeight: 0.88
    letterSpacing: "-0.005em"
    fontVariation: "'wdth' 62"
  headline:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "clamp(2.5rem, 5.4vw, 4.75rem)"
    fontWeight: 900
    lineHeight: 0.88
    letterSpacing: "0em"
    fontVariation: "'wdth' 62"
  title:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "2rem"
    fontWeight: 880
    lineHeight: 0.95
    letterSpacing: "0em"
    fontVariation: "'wdth' 64"
  status:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "clamp(1.75rem, 2.4vw, 2.25rem)"
    fontWeight: 860
    lineHeight: 0.95
    letterSpacing: "0.005em"
    fontVariation: "'wdth' 64"
  figure:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "clamp(2rem, 3.2vw, 3rem)"
    fontWeight: 860
    lineHeight: 0.9
    letterSpacing: "0em"
    fontFeature: "'tnum' 1"
    fontVariation: "'wdth' 66"
  brand:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "1.875rem"
    fontWeight: 900
    lineHeight: 1
    letterSpacing: "0.01em"
    fontVariation: "'wdth' 72"
  lead:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "clamp(1.0625rem, 1.4vw, 1.375rem)"
    fontWeight: 420
    lineHeight: 1.4
    letterSpacing: "0em"
    fontVariation: "'wdth' 100"
  body:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "1rem"
    fontWeight: 420
    lineHeight: 1.55
    letterSpacing: "0em"
    fontVariation: "'wdth' 100"
  action:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 820
    lineHeight: 1
    letterSpacing: "0.09em"
    fontVariation: "'wdth' 72"
  label:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 760
    lineHeight: 1.2
    letterSpacing: "0.14em"
    fontVariation: "'wdth' 72"
  coordinate:
    fontFamily: "Archivo, Helvetica Neue, Arial, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "0em"
    fontVariation: "'wdth' 80"
rounded:
  cut: "2px"
  none: "0px"
  light: "50%"
spacing:
  s1: "4px"
  s2: "8px"
  s3: "12px"
  s4: "16px"
  s5: "24px"
  s6: "32px"
  s7: "48px"
  s8: "64px"
  s9: "96px"
  gutter: "clamp(16px, 4vw, 48px)"
  rail: "26px"
components:
  tile-primary:
    backgroundColor: "{colors.buff}"
    textColor: "{colors.ink}"
    typography: "{typography.action}"
    rounded: "{rounded.cut}"
    padding: "0 22px"
    height: "48px"
  tile-primary-hover:
    backgroundColor: "{colors.buff-hi}"
  tile-big:
    backgroundColor: "{colors.buff}"
    textColor: "{colors.ink}"
    rounded: "{rounded.cut}"
    padding: "0 30px"
    height: "64px"
  tile-line:
    backgroundColor: "transparent"
    textColor: "{colors.print}"
    rounded: "{rounded.cut}"
    padding: "0 22px"
    height: "48px"
  tile-mat:
    backgroundColor: "{colors.mat}"
    textColor: "{colors.print}"
    rounded: "{rounded.cut}"
    padding: "0 22px"
    height: "48px"
  tile-mat-hover:
    backgroundColor: "{colors.mat-lift}"
  tile-ink-line:
    backgroundColor: "transparent"
    textColor: "{colors.ink}"
    rounded: "{rounded.cut}"
    padding: "0 22px"
    height: "48px"
  tile-ink-line-hover:
    backgroundColor: "{colors.buff-2}"
  btn-line:
    backgroundColor: "transparent"
    textColor: "{colors.print}"
    rounded: "{rounded.cut}"
    padding: "0 14px"
    height: "44px"
  btn-primary:
    backgroundColor: "{colors.buff}"
    textColor: "{colors.ink}"
    rounded: "{rounded.cut}"
    padding: "0 14px"
    height: "44px"
  btn-plate-primary:
    backgroundColor: "{colors.mat}"
    textColor: "{colors.print}"
    rounded: "{rounded.cut}"
    padding: "0 14px"
    height: "44px"
  nav-link:
    backgroundColor: "transparent"
    textColor: "{colors.print-2}"
    typography: "{typography.label}"
    rounded: "{rounded.none}"
    padding: "0 16px"
    height: "44px"
  nav-link-current:
    backgroundColor: "{colors.buff}"
    textColor: "{colors.ink}"
  seg-option:
    backgroundColor: "rgba(243, 239, 226, .06)"
    textColor: "{colors.print-2}"
    rounded: "{rounded.none}"
    padding: "6px 4px"
    height: "48px"
  seg-option-on:
    backgroundColor: "{colors.buff}"
    textColor: "{colors.ink}"
  plate:
    backgroundColor: "{colors.buff}"
    textColor: "{colors.ink}"
    rounded: "{rounded.cut}"
    padding: "24px"
  input-field:
    backgroundColor: "{colors.mat-deep}"
    textColor: "{colors.print}"
    rounded: "{rounded.cut}"
    padding: "0 12px"
    height: "44px"
  engine-light:
    backgroundColor: "{colors.signal-ready}"
    rounded: "{rounded.light}"
    size: "8px"
---

# Design System: NAGS

## Overview

**Creative North Star: "The Club Roll-Up Board"**

Every page is printed on the roll-up vinyl tournament board an improving player carries to club: a deep tournament-green mat with a fine matte grain and a soft overhead light, buff squares, and crisp printed coordinates. The mat is the ground of every page; nothing floats on a dark app shell. Words printed on the mat are condensed, heavy capitals in warm white print, as on the border of a real board. Anything that has to be read at length (the scoresheet, the contract, the game review, toasts and game-over sheets) is set on a buff plate in dark green-black ink, like a score card laid on the board.

The world refuses the category default of a dark shell with one neon accent above a row of equal cards, and refuses anything gamey, cartoonish, techy or terminal-like. Its one signature is the vinyl itself: coordinates printed on all four sides of every board, the homepage legend whose entries sit in the board's own rank rows, and the rolled end of the vinyl at the hero's edge that flattens as it scrolls up.

Actions are cut square in the opposite colour to their ground: buff on the mat, mat or ink on buff. A status never looks like an action: the game status is printed words, the engine's state is a round light beside them, and state chips are small condensed-caps labels with no hover, far below an action's 44px.

**Key Characteristics:**
- One ground: matte tournament-green vinyl (mat) behind every page, with a fixed grain and overhead light.
- Two voices of one family: Archivo condensed, heavy and uppercase on the mat; Archivo at normal width for reading.
- Buff plates in ink for reading surfaces; print on the mat for everything else.
- Square-cut actions in the opposite colour to their ground.
- Four-sided printed coordinates on every board; the club board is the default board.

## Colors

A committed two-material palette: green vinyl and buff card, with chalk yellow and flag red as the only signals.

### Primary
- **Tournament Mat** (#1c4b32): the ground of every page and the `theme-color`. Also the primary action colour on buff plates (`tile--mat`, plate `.btn.primary`) and the current move on the scoresheet.
- **Deep Mat** (#143927): inputs, selects, the off state of switches, and the ring between a board and its outer printed rule.
- **Mat Shade** (#0e2b1d): the base of overlays (loader, promotion picker at 72 to 84 percent).
- **Mat Lift** (#23593c): hover for mat-coloured actions.

### Secondary
- **Buff** (#f1ead5): plates, primary tiles on the mat, the current nav cell, the chosen segment.
- **Buff High** (#faf5e6): hover for buff actions; inset panels inside plates (review coach, verdict).
- **Buff Two** (#e6dcbf): hover for ink-line actions on buff; second and third rank medals.
- **Buff Rule** (#d3c6a1): ruled lines and outlines on buff.

### Tertiary
- **Chalk** (#e8c547): focus rings on the mat, selection, hint and last-move highlights (as `rgba(232, 197, 71, .5)` and `.62`), good outcomes, today's tag, the loading light, the turn ring.
- **Flag** (#b3321f): check (ruled inside a #d27d66 square), failed contracts, the eval midline, losses. Print on flag reaches 5.38:1.
- **Flag Light** (#ffb4a3): bad outcomes and errors printed on the mat (5.86:1).
- **Ready Light** (#7fc48f): the engine status light once the engine is ready, with a soft halo.
- **Move grades** (best #81b64c, excellent #96bc4b, inaccuracy #f7c631, mistake #ffa459, blunder #fa412d): small cut chips with ink symbols, used only for move classification in review and on the homepage review column.

### Neutral
- **Print** (#f3efe2): primary text on the mat (8.69:1).
- **Print Two** (#c4e0ca): secondary text, labels and nav on the mat (7.07:1).
- **Print Three** (#a4cbb0): tertiary text, coordinates, units (5.59:1 on the mat; 4.71:1 on the brightest part of its overhead light).
- **Ink** (#11261a): text on buff (13.28:1).
- **Ink Two** (#4a5e50): secondary text and labels on buff (5.81:1).
- **Rule** (rgba(243, 239, 226, .14)) and **Strong Rule** (rgba(243, 239, 226, .3)): printed rules on the mat, and the outline of line actions.

### Named Rules
**The Two Grounds Rule.** Print goes on the mat and ink goes on buff; there is no third surface colour and no text colour crosses grounds.

**The Opposite Colour Rule.** An action takes the colour opposite its ground: buff on the mat, mat or ink on buff. A secondary action is a line in that ground's rule colour.

**The Club Default Rule.** Boards print in club colours (light #efe7cf, dark #4f8a5e) by default; sage, walnut, ocean and slate override only the square and highlight variables on `html[data-theme]`.

## Typography

**Display Font:** Archivo (self-hosted variable font, weights 100 to 900, width 62 to 125 percent), falling back to Helvetica Neue and Arial.
**Body Font:** the same Archivo at normal width (100 percent) and weight 420.

One family, two widths. Anything printed on the mat (brand, nav, headlines, statuses, labels, coordinates, action text) is condensed (62 to 80 percent), heavy (700 to 900) and uppercase; reading text stays at normal width. Tabular figures are switched on wherever numbers align (`.num`, `.mono`, scores, ratings, the scoresheet, rule counters) and off by default in body text.

### Hierarchy
- **Display** (880, clamp(2.75rem, 6.1vw, 5.75rem), line-height .88, width 62%): the homepage headline across the full mat. The contracts page title runs larger (900, up to 8.5rem, .82).
- **Headline** (900, clamp(2.5rem, 5.4vw, 4.75rem), .88, width 62%): section titles, the leaderboard head, the all-contracts head. Contract names on plates use 900 at clamp(3rem, 7vw, 5.75rem), .86.
- **Title** (880 to 900, 2 to 2.25rem, .9 to .95, width 62 to 64%): column titles, the contract card title, the game-over title (3rem).
- **Status** (840 to 860, clamp(1.75rem, 2.4vw, 2.25rem), .95, width 64%): the game and puzzle status line, recoloured chalk for good and flag light for bad.
- **Figure** (860, clamp(2rem, 3.2vw, 3rem), .9, width 66%, tabular): record numbers, accuracy, analysis score, leaderboard values.
- **Brand** (900, 1.875rem, width 72%): the NAGS masthead name.
- **Lead** (420, clamp(1.0625rem, 1.4vw, 1.375rem), 1.4 to 1.45): the homepage offer and contract briefs, capped at 30 to 56ch.
- **Body** (420, 1rem, 1.55, normal width): reading text, capped near 40 to 50ch in columns.
- **Action** (800 to 820, .8125 to .9375rem, tracking .09 to .1em, width 72 to 75%, uppercase): tiles and buttons.
- **Label** (760, .75rem, tracking .14em, width 72 to 75%, uppercase): names a control group or a data column; print-2 on the mat, ink-2 on buff.
- **Coordinate** (700, .75rem, width 80%, print-3): board files and ranks; .6875rem below 720px.

### Named Rules
**The Printed Border Rule.** If it is printed on the mat, it is condensed, heavy and uppercase; if it is meant to be read, it is normal width and sentence case.

## Layout

Content sits in a 1440px column; full-bleed bands pad out to it with `--page-pad` (gutter of clamp(16px, 4vw, 48px), plus half the excess beyond 1440px). Spacing runs on a 4px-based scale (4, 8, 12, 16, 24, 32, 48, 64, 96); sections on the homepage are separated by 96px (64px under 720px).

The board is the layout's module. On the homepage one board square (`--sq`, clamp 52 to 86px, sized to the viewport height) sets the hero grid: the board spans eight square rows plus two rails, and the legend column beside it uses the same rows so every legend entry begins on a rank line. On play and puzzles the board takes the height left after the header and player strips (264 to 760px), with a side column of clamp(300 to 320px, 26 to 27vw, 380 to 400px) separated by clamp(28px, 3.5vw, 56px). On wide screens the play board is sticky while the side column scrolls.

Breakpoints: 1000px (play, home and leaderboard collapse to one column; the masthead tightens), 900px (puzzles and contracts collapse), 720px (the nav becomes a full-width four-cell rail under the brand; rails shrink to 20px, 16px on play).

Side columns are divided by printed rules (`1px solid` rule) rather than boxed into cards; only plates are filled.

## Elevation & Depth

The world is a flat sheet of vinyl with card laid on it. Depth comes from two soft ambient lifts under buff objects; the mat itself casts nothing except the roll.

**Shadow Vocabulary**
- **Lift Small** (`0 1px 0 rgba(0,0,0,.22), 0 6px 14px -8px rgba(0,0,0,.6)`): resting tiles, primary buttons, steps on the ladder, the masthead mark.
- **Lift** (`0 1px 0 rgba(0,0,0,.2), 0 16px 32px -18px rgba(0,0,0,.7)`): plates, toasts, hovered tiles and steps.
- **Sheet** (`0 30px 70px -20px rgba(0,0,0,.7)`): modal sheets over a 72 percent mat overlay.
- **Board Rule** (`0 0 0 1px rgba(243,239,226,.35), 0 0 0 5px var(--mat-deep), 0 0 0 6px rgba(243,239,226,.16)`): the printed double rule around every board.
- **Piece Drop** (`drop-shadow(0 3px 2px rgba(0,0,0,.22))`): pieces on squares; the dragged ghost lifts to `0 12px 10px rgba(0,0,0,.4)`.

### Named Rules
**The Laid Card Rule.** Only buff objects and pieces cast shadows, and every shadow is soft and falls straight down; line actions and printed text never lift.

## Shapes

Everything is cut square. Tiles, buttons, plates, inputs and chips carry a 2px corner, which reads as a cut card edge rather than a rounded control; board squares, segments, nav cells, swatches and promotion squares carry none. The only circles are the engine status light, legal-move dots on the board, and annotation markers on squares. Outlines are drawn as inset box-shadows (1px for fields and badges, 2px for line actions) so they never shift layout. Plates rule their lists with a 2 to 3px ink top rule and 1px buff-rule row lines, like a score card.

## Components

### Tiles (primary actions)
Square-cut buff on the mat. Buff fill, ink text, action type, 48px tall (64px for `tile--big`), 22px side padding, Lift Small at rest. Hover lifts 1px to Lift and lightens to buff-hi; active presses 1px down and drops the shadow; disabled is 40 percent opacity. Variants: `tile--line` (2px strong-rule inset, print text), `tile--mat` (mat on buff), `tile--ink-line` (2px buff-rule inset, ink text on buff). Chevrons are drawn with CSS borders, never glyphs.

### Buttons (play and puzzles controls)
Line squares on the mat: transparent, print text, 2px strong-rule inset, 44px tall. Primary is buff with ink and Lift Small. Inside plates and sheets the set inverts: ink text on buff-rule lines, primary in mat with print. Game actions stack an 18px stroke icon above the word (60px tall).

### Navigation
The masthead prints the knight mark on a 42px buff square and the NAGS name in brand type, with the sub-line in print-3. Nav links are condensed caps in print-2, 44px tall; the current page is a buff cell with ink. Under 720px the nav becomes a four-cell rail divided by rules.

### Plates
Buff, ink, 2px corners, Lift, 24px padding (up to 64px on the contract plate). Labels inside use ink-2; focus rings switch to ink.

### Segmented controls
Squares on the mat at 6 percent print, print-2 text; the chosen square is buff with ink. The opponent selector is a rank of five board squares in theme colours, each with a white piece (pawn, rook, knight, bishop, queen); the chosen square takes the board highlight and its name and rating are printed below it.

### Inputs and switches
Deep mat fields, 44px, strong-rule inset; focus becomes a 2px chalk inset. Switches are square tracks (40 by 22px) with a square thumb, buff and ink when on.

### Statuses
A status never looks like an action. The game status is status type printed on the mat. State chips (the contract's state, the player strip's level badge, the Contracts page's Today tag) are .6875rem condensed caps about 22 to 26px tall: outlined with a 1px rule, or filled in mat, flag or chalk for a settled verdict, with no hover and no lift. The engine status is a round 8px light plus condensed caps in print-2: chalk and blinking while loading, ready-light green with a halo when ready.

### Signature: the club board
Squares in theme colours inside the Board Rule, with coordinates printed in print-3 on all four sides in a 26px rail (20px under 720px). Last move and selection take chalk highlights; check is printed flag red; legal moves are ink dots, captures an ink ring. On the homepage the board's rank rows carry the legend, and below the hero the rolled end of the vinyl (34px, 26px on phones) flattens through a view timeline as it scrolls.

## Do's and Don'ts

### Do:
- **Do** put every page on the mat (#1c4b32) with its grain and overhead light.
- **Do** print text on the mat in print (#f3efe2), print-2 (#c4e0ca) or print-3 (#a4cbb0), and text on buff (#f1ead5) in ink (#11261a) or ink-2 (#4a5e50).
- **Do** cut actions square (2px) in the opposite colour to their ground.
- **Do** set printed words in Archivo condensed (62 to 80 percent), heavy and uppercase, and reading text at normal width, with tabular figures where numbers align.
- **Do** print coordinates on all four sides of every board, and default boards to the club theme.
- **Do** keep touch targets at least 44px and respect reduced motion (the roll stays rolled).

### Don't:
- **Don't** use a dark app shell with one neon accent above a row of equal cards.
- **Don't** make it gamey or cartoonish, or techy and hacker-like (neon on black, terminal styling).
- **Don't** draw a status as an action: no 44px tiles, hovers or lift for states; print it, chip it small, and give the engine a round light.
- **Don't** round actions into pills or soft cards.
- **Don't** use a second typeface or a system display face; Archivo carries every voice.
- **Don't** add eyebrow labels or kickers above headlines; a label names a control group or a data column.
