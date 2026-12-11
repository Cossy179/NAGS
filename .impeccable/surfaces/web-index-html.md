---
version: 1
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: ["web/play.html","web/puzzles.html","web/challenges.html"]
---

# Surface brief: NAGS homepage (and site world)

- Scope: web/index.html (Persuade). The same world extends to play.html, puzzles.html and challenges.html, which are Operate surfaces: the world lends type, palette, density and the one signature move, and those pages keep standard controls and their tested ids.
- Audience: improving chess players, on a phone (touch) or a laptop (keyboard and mouse).
- Job: understand in seconds that NAGS is a complete, free daily practice (play five levels, review every game, today's puzzle, today's contract), then act.
- Proof on the page: today's daily puzzle, playable on the homepage (no engine); today's contract with its objective; the visitor's own progress from local storage.
- Success: the site earns trust as a serious place to improve.
- Feels wrong: gamey or cartoonish; techy or hacker (neon-on-black, terminal styling).
- Untouchable: the name NAGS, the knight logo mark, the Burnett piece set, all play.html ids and behaviour, relative URLs under /NAGS/, and no engine or leaderboard.js outside play.html.

## Direction contract

THESIS: The page is the roll-up vinyl tournament board that every improving player carries to club: matte tournament-green vinyl, buff squares and printed coordinates. It refuses the category default of a dark app shell with one neon accent above a row of equal cards.

OWN-WORLD: Committed palette. Deep tournament-green vinyl is the ground of every page. Buff, taken from the light squares, carries reading plates and tiles. Text on buff is dark green-black ink; text on the mat is warm white print. Actions are squares in the opposite colour to their ground (buff on green, green on buff), cut square. Archivo (variable width) is set condensed, heavy and uppercase for anything printed on the mat (brand, nav, headlines, coordinates, labels) and at normal width for reading text, with tabular figures. Material: fine matte grain, crisp printed rules, coordinate rails framing every board, and the roll of vinyl itself.

STORY: The player lands on today's puzzle already set up on the club board and can move a piece at once. A printed headline and one line explain the whole package: five opponents, game review, the daily puzzle and the daily contract, free on your device. The player's own record sits beside the board. Next to it are Quick Play and Today's contract; below are the contract plate, the ladder of opponents and the puzzle library.

FIRST VIEWPORT: Desktop: a full-bleed green mat. The top edge prints the knight-and-NAGS brand on the left and the nav in condensed caps on the right. A huge condensed headline is printed across the full width of the mat. Beneath it, the daily puzzle board (about 560–620 px) sits in its coordinate rail, playable, with the opponent's first move already played. To its right, the mat's printed legend strip carries the one-line offer, the Quick Play buff tile (the primary action, the product's own name for a game against NAGS), a Today's contract action and the player's record (streak, solved, contracts). The rolled end of the vinyl sits at the bottom edge and unrolls as the page scrolls. Mobile: brand, then the nav as a four-cell rail, then the headline, then the one-line offer and a full-width Quick Play tile, then the full-width playable board, then the record.

FORM: Club roll-up vinyl tournament board, grounded candidate 5 of 7 (assigned by the degraded roll; no challengers). SEED REFERENCE seed:295ad5a019f674b1.

FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"

## Resolved decisions
- The play page's default board theme is "club" (the site's own vinyl); sage, walnut, ocean and slate remain as options.
