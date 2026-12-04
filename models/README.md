# Models

The application loads shot models from `models/candidates/<name>/`:

| Name | Classes | Contents | Status |
|---|---|---|---|
| `five_class_v1` | cover, pull, square cut, straight drive, defensive shot | `seed0/`, `seed1/`, `seed2/` → `lstm.keras` (≈ 0.6 MB each) + `candidate.json` | Main model |
| `own_domain_v2` | cover, pull, square cut | 3 × (`lstm.keras` + `cnn_head.keras`) | Fallback; also needs the legacy MobileNetV2 CNN |

The model card for the main model is [`five_class_v1.model_card.json`](five_class_v1.model_card.json) (architecture, training data, gates, SHA-256 of each weight file).

## Why the weights are not in this repository

The weights were trained partly on CricShot10-derived clips, whose authors state the data may be used **for research purposes only**, and partly on recordings of a person. Publishing derived weights publicly needs a deliberate decision. Options:

1. Keep weights private and share on request with recruiters/reviewers.
2. Publish them as a GitHub Release with a "research use only" notice.
3. Retrain on own recordings only and publish those weights freely.

To run the app locally, copy the folders above into `models/candidates/` and check each file against the SHA-256 in the model card.
