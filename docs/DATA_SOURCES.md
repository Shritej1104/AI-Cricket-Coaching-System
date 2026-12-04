# Data sources

No video is stored in this repository.

| Source | Content | Used for | Licence / terms |
|---|---|---|---|
| [CricShot10](https://github.com/ascuet/CricShot10) (Sen et al., *Sensors* 21(8):2846, 2021) via [rokmr/cricket-shot on Hugging Face](https://huggingface.co/datasets/rokmr/cricket-shot) | Short broadcast clips of 10 batting shots; 5 used here (cover, pull, square cut, straight, defense) | Training (DEV, 651 clips) and held-out test (165 clips) after de-duplication | Hugging Face card: Apache-2.0. Original CricShot10 repository: data for research purposes only. Underlying broadcast rights are not established, so clips and derived weights are not redistributed. |
| Earlier broadcast compilation pool ("coachtesting") | 3 classes, edited broadcast compilations | Training only | Source to be confirmed; not redistributed |
| Own recordings | 13 phone clips, one batter, one net session (5 cover, 4 pull, 4 square cut) | Training + leave-one-clip-out test, timing annotations | Personal; not published |

## Why more broadcast data is not enough

Broadcast clips add players and matches but not the target camera position, distance, lighting or portrait framing. The experiments showed that adding own-camera clips is what moved own-camera accuracy (from chance to 10/13). The next data step is a new, format-balanced own recording session — see [RECORDING_PROTOCOL.md](RECORDING_PROTOCOL.md).

## Citation

Sen A., Deb K., Dhar P.K., Koshiba T. "CricShotClassify: An Approach to Classifying Batting Shots from Cricket Videos Using a Convolutional Neural Network and Gated Recurrent Unit." *Sensors* 21(8):2846, 2021.
