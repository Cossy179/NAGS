---
version: 2
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: ["web/hours.css","web/home.js","web/play.html","web/puzzles.html","web/challenges.html"]
---

# Surface brief: NAGS homepage (After Hours)

- Source of truth: `DESIGN.md` (After Hours · Homepage specification, version 1.0, 12 December 2026). It supersedes the green vinyl (club board) and cobalt Fork directions. `PRODUCT.md` stays the source of truth for features and behaviour.
- Scope: `web/index.html` only (Persuade), styled by the standalone `web/hours.css`. `play.html`, `puzzles.html` and `challenges.html` (Operate surfaces) keep their current `kit.css` styling until the homepage is visually approved; do not extend the superseded vinyl direction there, and do not roll After Hours out to them before approval.
- Audience: improving chess players, on a phone (touch) or a laptop (keyboard and mouse).
- Job: start a game against NAGS in one tap, or play today's puzzle right on the homepage; see today's Contract objective.
- Proof on the page: the live daily puzzle board (real setup move, real side to move) and today's real Contract objective.
- Untouchable: the name NAGS, the Burnett drawings (now in a ceramic glaze, credited), all play.html ids and behaviour, relative URLs under /NAGS/, no engine or leaderboard.js outside play.html, saved puzzle progress and Contract scoring.

## Direction contract

THESIS: After hours at a beautifully made chess set: a dark plum room, warm ceramic pieces on a flat bone and smoked-plum board, and one vermilion action. The live board is the centrepiece; Play now is the strongest action; Play, Puzzles and Contracts are prominent destinations.

OWN-WORLD: Canvas #160F14, ivory text #F3E8D7, secondary #C8B8B0, action #FF634A with #160F14 on it, squares #DBCCB4 and #503B43. Archivo (compact grotesk, self-hosted, OFL) for navigation, headline, body and controls; Newsreader (restrained serif, self-hosted, OFL) for the wordmark and the italic turn label. 8px rhythm, hairline dividers, square corners, no gradient or texture over text, no glass, no neon borders, no decorative chess pieces.

STORY: The masthead names the three destinations. The headline "Beat the machine." and one sentence lead straight to Play now; a ruled row below it carries today's Contract and its objective. Beside it, today's puzzle is already set up with the opponent's move played and can be solved by touch or keyboard, with Hint and feedback right under the board.

FIRST VIEWPORT: Desktop (1440×900): 48px gutters, an 80px masthead (serif wordmark left; Play, Puzzles, Contracts spread over the board column, Play marked in vermilion; hairline below), then the pitch on the left, grouped at the board's vertical centre, and the puzzle on the right: Daily Puzzle and the side to move, the complete board (about 630px), Hint and feedback, and a quiet margin. Phones (375×667, 390×844): wordmark and the three modes on one row, headline, sentence, full-width Play now, the Contract row, the puzzle label and turn, and all 64 squares in the first viewport; Hint and feedback follow directly.

FORM: Built from the supplied specification; the reference image `docs/design/NAGS-After-Hours-Play-First.png` named in DESIGN.md was not attached to the request and is not in the repository yet.

FINISH: The review gate in DESIGN.md §5: screenshots at 1440×900, 390×844 and 375×667 (first viewport, selected piece, solved), touch and keyboard moves, focus order, reduced motion, wrong move and quick retry, reveal not counted, solved progress across reload, zoom and larger text, and the related routes.

## Resolved decisions
- Board states each have their own shape: last move = honey glaze (#E6C48C / #8A6A47), selection = vermilion corner brackets edged in plum, legal move = dot (plum on light squares, ivory on dark), capture = ring, check = salmon or brick square with hatching, hint = dashed vermilion frame, keyboard focus = ivory and plum double ring that stays under the piece.
- Coordinates sit on the canvas: ranks to the left of the board, files below it, in Secondary Text.
- After a solve, "Puzzle solved" takes the turn line above the board and the Hint slot becomes "More puzzles"; on short phones the feedback row is scrolled into view without moving focus.
- The masthead uses the serif wordmark that DESIGN.md asks for; the knight stays as the site icon (PRODUCT.md's logo commitment). Whether the knight should also sit beside the wordmark is open for the visual review.
