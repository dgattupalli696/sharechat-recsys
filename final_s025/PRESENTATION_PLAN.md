# ShareChat RecSys Finale — Presentation Plan

**Event:** Saturday 5 Dec 2026, 2:00 PM, ShareChat HQ Bangalore
**Slot:** 30 min talk + 15 min Q&A
**Audience:** ML leadership + CEO/Co-founder → lead with decisions and evidence, keep math light, have depth ready for Q&A.

---

## The story in one sentence

> We beat our own score 6 times in a row under a strict serving constraint by trusting a validation process that predicted the private leaderboard — and we threw away a 0.886 score to do it.

## Narrative arc

1. **Hook** — We had 0.886 on the public board. Then we deleted it.
2. **Constraint** — Row-independent serving means each prediction sees one row. That reset us to 0.8337.
3. **Method** — Two chronological validation folds, a fixed promotion gate, and a habit of killing ideas that didn't transfer.
4. **What worked** — Embedding geometry, duration-relative features, tree diversity, and a few neural models that disagreed usefully with trees.
5. **Proof** — Validation, public, and private scores moved together for every submission.
6. **Production view** — What we would actually ship, and what we'd try next.

---

## Slide plan (≈15 slides, 30 min)

| # | Slide | Time | Key content |
|---|---|---:|---|
| 1 | Title | 0:30 | Team, final score: **0.83747 private**, row-independent |
| 2 | The hook | 1:30 | Public 0.886 with request features → removed after host clarification → restart at 0.833 |
| 3 | The problem | 2:00 | 1.54M train / 1.04M test rows, ~5% watch rate, 622 masked features, 14 × 32-d embeddings; test is the 3¼ days *after* train |
| 4 | Why row-independence is hard | 2:00 | Request size alone has univariate AUC 0.757; it isn't available at serving time. Everything must come from one row |
| 5 | Validation design | 3:00 | Two chronological folds (earlier + primary); choose weights on earlier, confirm frozen on primary; +0.0003 gate before any full refit; request-cluster bootstrap intervals |
| 6 | Validation predicted the leaderboard | 2:30 | Table/chart below — every step up in validation went up on private |
| 7 | Feature idea 1: embedding geometry | 2:30 | User × post cosines and dot + bias scores; `cos(32,43)` is the #2 feature after duration |
| 8 | Feature idea 2: duration-relative signals | 2:00 | Watch rate falls from ~7% (short videos) to near zero past 230 s; compare user watch-time history to this video's length |
| 9 | Feature idea 3: learned matches | 2:00 | Train-fitted paired embedding rotations and match landmarks — frozen at test time |
| 10 | Model families | 2:30 | XGBoost (depth 6/8/12), LightGBM, TabM k32 with periodic embeddings, DCNv2, gated MLP — chosen because they *disagree*, not because each is best |
| 11 | The ensemble | 2:00 | 19 models, pointwise logit blend; weights picked on the earlier fold only |
| 12 | What didn't work | 2:00 | Item/user watch-rate lookups, pair history, CatBoost with IDs, drift removal, duration-routed experts, weighted loss, category embeddings — each tested on two folds and dropped |
| 13 | Production recommendation | 2:00 | Ship a small subset (e.g., one XGBoost + one neural net) — most of the gain comes from a few models; all preprocessing is frozen lookup/arithmetic per row |
| 14 | Lessons + next steps | 1:30 | Trust validation over public board; diversity beats tuning; next: distillation from a request-aware teacher at *training time only* (if allowed), longer-horizon validation |
| 15 | Thank you / Q&A | 0:30 | Repo + release links |

Buffer: ~1.5 min.

---

## Core evidence table (Slide 6)

| Submission | Change | Validation AUC | Public AUC | Private AUC |
|---|---|---:|---:|---:|
| S003 | Single TabM k32 | 0.840454 | 0.83349 | 0.83518 |
| S004 | 4-model vote | 0.840806 | 0.83365 | 0.83546 |
| S022 | + Cosine XGBoost | 0.841540 | 0.83466 | 0.83637 |
| S023 | + 4-tree blend, re-weighted | 0.841990 | 0.83504 | 0.83677 |
| S024 | + duration, rotations, landmarks | 0.842296 | 0.83551 | 0.83733 |
| **S025** | + enriched XGBoost, TabM, DCNv2 | **0.842412** | **0.83562** | **0.83747** |

Total private gain over S004: **+0.00201 AUC**, monotonic at every step.

Optional contrast line: S017 (request features, not eligible) — 0.88648 public / 0.88750 private.

---

## Charts to build

1. **Staircase chart** — validation vs public vs private for S003 → S025 (three lines, same direction).
2. **Watch rate vs video duration** — shows why duration features matter.
3. **Model correlation heatmap** — trees vs neural nets (e.g., quantile MLP correlation ≈ 0.935 with anchor vs XGBoost ≈ 0.99).
4. **Experiment funnel** — ideas tried → passed earlier fold → passed primary → shipped.
5. **Architecture diagram** — raw row → features → 4 model families → logit blend → probability.

---

## Q&A prep (likely questions)

| Question | Answer sketch |
|---|---|
| Why is private ~0.005 below validation? | Test is 0–3 days *after* train; validation is 0–10 h ahead. The gap was uniform across submissions, so rankings still held. |
| Isn't a 19-model ensemble too heavy for serving? | Yes — we'd ship 2–3 models. The full blend added only a few ten-thousandths over the strongest pair. |
| How do you guarantee row independence? | No `request_id` anywhere in features; all scalers/vocabularies/rotations fitted on train only; automated checks that single-row, batch, and reversed-batch predictions match. |
| Why did you also select a request-feature submission? | Kept as a hedge before rules were final; disclosed it and submitted only S025 for review. |
| Most important features? | Video duration (`feature54`), user × post embedding cosines, user×post historical watch rates (`feature418/419`). |
| Biggest single jump? | Adding diverse XGBoost trees and re-weighting the blend (S022 → S023) and the cosine XGBoost (S004 → S022). |
| What would you do with more time? | Training-time distillation from a request-aware teacher (row-only at serving), longer-horizon validation, cheaper single-model distillation for serving. |
| Did you use external data / test labels / pseudo-labels on test? | No. |
| How reproducible is it? | Public repo, frozen notebooks, release with all 19 trained models + preprocessors and a SHA-256 manifest. |

---

## Prep checklist

- [ ] Build slides (Google Slides or PowerPoint) from this plan
- [ ] Generate the 5 charts from saved validation predictions
- [ ] Rehearse to 28 minutes
- [ ] Test laptop + HDMI/USB-C adapter; bring PDF backup on USB
- [ ] Have repo and release open in browser tabs for Q&A
- [ ] Confirm travel to Bangalore, arrive by 1:45 PM at reception
