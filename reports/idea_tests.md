# Tests of the five ideas, 26 December 2026

All scores are balanced accuracy on prompts the models never saw (5 folds, split by prompt).
The base is our **small CPU models** (0.370), not the public notebooks (0.77 to 0.78).
The public readers were trained on all of `train.csv`, so they can't be tested fairly on it.
A gain here is a hint, not a leaderboard forecast.

| Idea | Result | Change | 95% range | Decision |
|---|---:|---:|---|---|
| 1. Adaptive blend, logistic | 0.387 | +0.020 | +0.001 to +0.038 | Keep, retest on the big readers |
| 1. Adaptive blend, shallow trees | 0.376 | +0.009 | -0.011 to +0.027 | Drop |
| 2. Fingerprints from Qwen2.5-0.5B | 0.368 | -0.003 | -0.014 to +0.010 | Drop at this size |
| 4. Specialists for look-alike models | 0.363 | -0.004 | -0.010 to +0.002 | Drop in this form |
| 5. Contrastive reader | not tested | | | Needs GPU time |

The range covers which prompts were drawn, not every choice made in the test.
Idea 1 was one of several tries and its range only just clears zero.

## Idea 3: rebuilding prompt groups

Settings were chosen on 75 prompts and scored on the other 75, with 1 to 4 answers each.

| Method | Precision | Recall | F1 | Exact group |
|---|---:|---:|---:|---:|
| Word overlap, public setting | 0.989 | 0.905 | 0.945 | 0.872 |
| Word overlap, retuned | 0.965 | 0.940 | 0.952 | 0.885 |
| MiniLM meaning vectors | 0.928 | 0.936 | 0.932 | 0.848 |
| Both | 0.986 | 0.921 | 0.952 | 0.881 |

The public grouping is already good, so better grouping has little room to help.
The nomic embedding model failed to load and was not tested.

Knowing the true group added 0.022, 0.016 and 0.000 in three random draws.

## How to repeat

```
python3 src/token_fingerprint.py
python3 src/prompt_reconstruction.py
python3 src/screen_ideas.py
```
