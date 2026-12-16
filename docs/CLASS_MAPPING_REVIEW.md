# 历史归档：Class semantics — review required before P1 PASS

> 以下是旧十类模型的设计与操作记录，所列审核入口和映射模板已停用。现行 34 类使用[官方编号](DATA_POLICY.md)和[本地数据审核流程](P1_DATA_TOOLING.md)。

Canonical source of truth: `configs/classes.json`; generated/training YAML must agree exactly.

| ID | Output | HaGRID candidate | Visual confirmation against Espressif illustration | Notes |
|---:|---|---|---|---|
| 0 | one | one | PENDING | Inspect left/right index finger and flips |
| 1 | two | two_up | **PENDING** | Compare official "two" sign, avoid `peace`/`two_up_inverted` conflation |
| 2 | three | three | PENDING | Explicitly compare `three2`, `three3`, `three_gun` signs |
| 3 | four | four | PENDING | Different orientations/handedness |
| 4 | five | palm | **PENDING** | Check official open-five vs HaGRID palm and stop |
| 5 | like | like | PENDING | Compare `dislike`, other thumbs poses |
| 6 | ok | ok | PENDING | Index-thumb circle visibility at 224 |
| 7 | no_gesture | no_gesture | PENDING | Per-hand box and other non-command conversion rule |
| 8 | call | call | PENDING | Compare official "call" orientation |
| 9 | dislike | dislike | PENDING | Contrast thumb-down vs folded hand |

Official reference: https://github.com/espressif/esp-dl/blob/v3.3.14/examples/hand_gesture_recognition/gestures.png

HaGRID source: https://github.com/hukenovs/hagrid/blob/Hagrid_v2-1M/images/gestures.png

**Decision gate**: for each class, record sample IDs only in private local QA, reviewer and review date, accepted / rejected visual variants, mapping rationale and any confusion notes. Never change class indices without an explicit versioned compatibility break. In case of mismatch, refine allowed source selection or gather separately licensed data; do not silently change target ten classes.


## Figure-to-figure comparison: 2026-10-20 (NOT a signed sample review)

The ESP-DL v3.3.14 official gesture illustration (Git blob `64c4e7c856780d50ecfe17f62f94d491362c48d8`) shows `two` with separated index/middle fingers (V). The HaGRIDv2 official illustrated catalog (Git blob `c766c4eec61481326235c0dc8d464d5c6ff9d9b1`) shows `two_up` with much closer fingers; HaGRID `peace` appears more similar to ESP-DL's V. Therefore **`two_up → two` is an elevated-risk provisional mapping, NOT approved**. Do not train `peace` as class-7 negative; keep it and its variants in quarantine.

`palm → five` appears similar at figure-level, but `stop` variants may be confusable; licensed real samples, rotations, mirrors, multiple hands, distance and occlusion must still be reviewed. Full 34-source policy: [HARD_NEGATIVES.md](HARD_NEGATIVES.md).

## Explicit contrasts required for mapping signoff

The programmatic visual signoff now requires the private reviewer to list the following **actually compared** source variants in `contrasts_reviewed` for the relevant output: `two_up` versus `peace, peace_inverted, two_up_inverted`; `palm` versus `stop, stop_inverted`; `three` versus `three2, three3, three_gun`; `one` versus `point, mute`. Simply copying the fields from the unsigned template **is not proof of visual review**. The fields are a completeness guard; P1 acceptance still requires human evidence.


## Repeatable train-only evidence procedure

[P1_VISUAL_REVIEW.md](P1_VISUAL_REVIEW.md) documents how to generate a private HTML contact sheet and bind explicit human match/mismatch/uncertain decisions to the actual source image hashes. The source tests are synthetic only; **actual HaGRIDv2 visual mapping signoff remains PENDING**. Do not train on `peace` as a negative until the numeral-two mapping is adjudicated.


## P1-06 signed evidence workflow

The [P1-06 campaign](P1_TEN_CLASS_VISUAL_REVIEW.md) groups all 20 required canonical and lookalike train photo sources into one/two/three/five/remaining. Each recorded human class decision must be reviewed against official ESP-DL figures and actual licensed per-hand boxes. A structural verifier reports uncertain primaries and possible aliases, while the consolidated mapping remains **deliberately unsigned, with all `approved:false`**. No code/CI may automatically approve `two_up→two`, `palm→five` or any output class.
