# L1 rules fixture — 2026-1116-霖度C-01 (user-confirmed court, 29.97 fps, stride 1)

Built from the 2026-12-09 offline rule experiment (work/rule-extensions-20261209: `make_fixture.py`, reference
`item1-actions/lib.py::apply_rules` with `set_fill` off, then `item6-endings/rules.py::apply_end_rules` with
`score_fill`, `score_relabel`, `net_3d`, `block_drop` off). `yp_video.action.grammar.apply` must reproduce
`expected_events.json` (tests/test_action_fix_rules.py::test_matches_offline_experiment).

## Files

| file | content |
|---|---|
| `online_events.json` | the live pass's action events (score >= 0.15 already applied), sorted by frame: `[{frame, label, score, xy:[x,y], visible}]`; `frame` is the native frame number |
| `rallies.json` | rally spans in seconds, as predicted (unpadded): `[{start, end}]` |
| `scores.npz` | `labels` (9 str, order of columns 1..9), `scores` float16 `[T, 1+C]` (col 0 background; mean over clips = `ClipAccumulator.mean_scores()`), `xy` float32 `[T, 2]`, `visible` bool `[T]`, `fps` float, `stride` int. Row i = native frame `i * stride` (here stride 1, T = 32828) |
| `thresholds.json` | the 9 rule thresholds |
| `expected_events.json` | events after the rules, sorted by frame: `[{frame, label, rule}]`; `rule` is null for untouched online events, else `serve_fill`/`receive_fill`/`receive_relabel`/`set_relabel`/`ground_fill`/`net_fill_end`/`net_fill_mid` |

`xy`/`visible` caveat: the user-corner dense run did not save the loc/vis heads, so `xy`/`visible` equal the online
events' values at those events' frames and `(0,0)`/False elsewhere. The expected output does not depend on them
(no L1 rule reads xy); a filled event's xy should be `xy[frame / stride]`.

Coverage in this match: 326 online -> 347 events; serve_fill 8, ground_fill 8, net_fill_end 7, receive_relabel 5,
set_relabel 1, 2 end events dropped (end_dedupe / mid_end_drop). No receive_fill or net_fill_mid fires here.

## Semantics the reference relies on (match these to reproduce the expected output)

- Times: TOL = 6 frames = 0.2 s at 30 fps (`round(0.2 * fps)` native frames); rally padding 2 s; ground_fill
  window ends 1 s after the rally end. Score row for native frame f is `f // stride`.
- `class score(f, label)` = `scores[f, 1 + labels.index(label)]`; `best_frame(label, lo, hi)` = argmax over `[lo, hi)`
  clamped to `[0, T)`; nothing if empty.
- Touch classes {serve, receive, set, spike, block}; end classes {ground, score, antenna}.
- Touch rules use padded spans `(start-2, end+2)` s; an event's rally = first padded span containing it.
  1. serve_fill: per span, first touch inside it not a serve -> best serve in `[int((start-2)*fps), first.frame - TOL)`, add if >= tau.
  2. receive_fill / receive_relabel: over consecutive touches (online + added serves) in the same rally, a in {serve, spike}
     and b in {set, spike}: best receive in `[a+TOL, b-TOL)`; add if >= receive_fill, else if `score(b, receive) >= receive_relabel`
     relabel b to receive. Relabels mutate the event in place, so the next pair (b, c) sees the new label; receives added in this
     pass are not seen by later pairs of the same pass.
  3. set_relabel: consecutive touches (re-sorted, incl. added) receive, receive, spike in one rally and `score(middle, set) >= tau` -> middle becomes set.
- End rules, per raw rally in order, on events in `[(start-2)*fps, (end+2)*fps]`:
  1. mid_end_drop: an end event with a touch after it in the window and score < tau is dropped.
  2. end_dedupe: among the remaining end events, all but the highest score are dropped if score < tau (1.01 = always).
  3. ground_fill: if no end event after the last touch (or after `int(start*fps)` with no touches): best ground in
     `[last + TOL, int((end + 1) * fps))`, add if >= tau.
  4. net fills over consecutive events of the window (after step 3), skipped when a net already lies strictly between a and b:
     a touch and b an end event -> net_fill_end; else a in {serve, spike} and b == receive -> net_fill_mid. Best net in
     `[a+TOL, b-TOL)`, add if >= tau. Added nets are not seen by later pairs.
- Blocks are never added or relabelled.
