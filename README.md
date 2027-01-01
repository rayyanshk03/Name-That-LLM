# Name That LLM

Kaggle competition: say which of 18 models wrote a short passage. https://www.kaggle.com/competitions/name-that-llm

- **Join and accept the rules by:** 6 January 2027, 23:59 UTC (05:29 IST on 7 January)
- **Last submission:** 14 January 2027, 23:59 UTC (05:29 IST on 15 January)
- **Score:** balanced accuracy, so every model counts equally. Random guessing gives 0.056.
- **Limits:** 5 submissions a day, 2 final picks, notebook up to 9 hours, internet off.
- **Awards medals:** yes.

## Status
First real score on 25 December: **0.320** (5 folds grouped by prompt, official data only, not submitted). See `reports/cv_train_only.txt`. The classifier comparison in `src/compare.py` was interrupted after 1 of 5 folds and is not worth finishing: text statistics can't reach a medal. The way forward is in [PLAN.md](PLAN.md): start from a public 0.775 notebook, then add our own model.

**Submissions**

| Date | Entry | Public score |
|---|---|---|
| 25 Dec 2026 | Unchanged copy of [Who am I 2?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i-2) by romantamrazov (Apache 2.0) | **0.775**, place 407 of about 11,530 on 26 Dec at 04:40 IST (same as the author's own score) |
| 25 Dec 2026 | unchanged copy of [ntllm 0781](https://www.kaggle.com/code/posuto/ntllm-0781-five-bicl-maxk6-pair-merged) by posuto | no score, ran out of time |
| 26 Dec 2026 | our combined notebook, build 3c42c96016: five readers, repeated-author steps, faster Mistral, time guard | 0.759, worse than the plain copy |
| 1 Jan 2027 | Unchanged copy of [ntl-0780-bicl4-eq-guarded](https://www.kaggle.com/code/souvikdbiswas/ntl-0780-bicl4-eq-guarded) by souvikdbiswas, version 2, internet off | 0.780 (author's score 0.780) |
| 1 Jan 2027 | Unchanged copy of [ntl-0796-writer-repro](https://www.kaggle.com/code/chunjiangmaomao/ntl-0796-writer-repro) by chunjiangmaomao, version 1, internet off | 0.770 (author's score 0.796) |
| 1 Jan 2027 | Unchanged copy of [0.797 Peer Rerank](https://www.kaggle.com/code/fjnulinweisong/0-797-fjnuslw-peer-rerank-no-extra-llm-passes) by fjnulinweisong, version 1, internet off | scoring (author's score 0.797) |

What other people report (not our results): text statistics on the official data score about 0.35 on the public board, the same idea with extra public passages about 0.42, and full public pipelines about 0.73. On 25 December first place was 0.857 and 99th was 0.781.

## Run it
1. Accept the rules on Kaggle and put `train.csv` and `test.csv` in `data/`.
2. `python src/baseline.py cv` gives the score on official data only.
3. Optional: put `ntl_open_pool.parquet` (250 MB, dataset `crtproduction/name-that-llm-open-pool`) in `data/`, then run `python src/baseline.py cv-pool`.
4. `python src/build_notebook.py` rebuilds `notebook/baseline_cpu.ipynb`, the file to upload to Kaggle.

## Rules of thumb
- Keep each prompt in one fold. All 18 models answer the same prompts, and mixed folds give misleading scores.
- Scores from models trained on the extra passages are reported to read 0.03 to 0.04 higher locally than on the board.
- Don't force one passage per model within a prompt. Others gained locally and lost on the board.
- Don't put competition data in a public repo, and don't share code privately outside the team.
