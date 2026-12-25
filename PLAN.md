# Plan: aim for the top, secure a medal on the way

Checked on 25 December 2026. Final submissions close 15 January 05:29 IST. Joining and team merges close 7 January 05:29 IST.

## Where the lines are (public board, 11,460 teams)
| Place | Score | How we know |
|---|---|---|
| 1st | 0.857 | leaderboard |
| 3rd | 0.847 | leaderboard |
| 10th (last prize and near the gold line) | 0.836 | leaderboard |
| 99th | 0.781 | leaderboard |
| Silver, top 5% (573rd) | about 0.770 | a 0.770 team was 559th |
| Bronze, top 10% (1,146th) | about 0.768 | a 0.768 team was 1,106th |
| Our text baseline | 0.320 | our own grouped CV, not submitted |

These lines keep rising as people copy better public notebooks. The final ranking uses the other 60% of the test. A forum simulation puts public-to-private swings at about 0.02.

## Starting point
Public notebook "0.770 | Bi-Cluster Readers improved, groups of 6" by ArtKoo (Apache 2.0), built on work by omerfarukmerey, stupidxie's team, lightningv08 and others. Credit them all.
https://www.kaggle.com/code/artkoo/0-770-bi-cluster-readers-improved-groups-of-6
- Kaggle staff confirmed that public weights and public community datasets may be used.
- It runs close to the 9-hour limit, so a new model must replace a weaker part, not just be added.
- Many teams run the same notebook. On its own it can't reach the top.

## What we add
1. **Our own group reader.** Models that read several answers to one prompt together gave the biggest recent gains (a third one: 0.764 to 0.769). Train one on Open Pool prompts that many of the 18 models answered, reading up to 6 at a time.
2. **The hard pairs.** gemini-3.7-flash vs 3.8-flash, and claude-fable-5 vs glm-5.3 vs glm-5.3-flash. Most remaining errors are reported there.
3. **Honest validation.** Hold out whole prompts and score with 1 to 4 answers per prompt, like the hidden test. Full 18-answer groups give gains that vanish on the board.
4. **A strong team.** Top teams combine different data and models. A good reader of our own is what makes us worth merging with.

## Schedule
| Dates | Work | Done when |
|---|---|---|
| 25-26 Dec | Copy the 0.770 notebook, submit unchanged | We see about 0.77 on the board |
| 26-28 Dec | Get the Open Pool, build the group data and the hold-out | The hold-out ranks known public readers sensibly |
| 28 Dec-2 Jan | Train our group reader on Kaggle GPU or TPU | It beats 0.745 alone on the fresh hold-out |
| 2-5 Jan | Swap it into the notebook, one change per submission | A gain of 0.0075 or more, or it is dropped |
| by 5 Jan | Decide on a team merge (your call) | Merged, or staying solo |
| 6-12 Jan | Second reader or hard-pair model, then blend | Hold-out and board agree |
| 13-14 Jan | Choose two final entries, leave spare time for reruns | Both finish well under 9 hours |

## Don'ts
- Don't force one author per prompt group: others lost 0.011 to 0.03 on the board.
- Don't trust differences under about 0.0075.
- Don't generate data with the Kaggle Benchmarks quota: the hosts said it isn't meant for that.
- Don't label test passages by hand, or share code or data privately outside the team.
