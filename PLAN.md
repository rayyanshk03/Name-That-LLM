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

## Starting point (changed on the evening of 25 December)
The 0.770 notebook by ArtKoo no longer runs as a copy: one of its inputs (`ntl-mistral-nf4`) is not accessible any more. Better public notebooks appeared the same day.

| Order | Notebook | Score | Why |
|---|---|---|---|
| Submission 1 | [Name That LLM - Who am I 2?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i-2) by romantamrazov | 0.775, shown by Kaggle | four group readers, all inputs exist, check run took 8 minutes |
| Submission 2 | [ntllm 0781 five bicl maxk6 pair merged](https://www.kaggle.com/code/posuto/ntllm-0781-five-bicl-maxk6-pair-merged) by posuto | 0.781 only in the title, Kaggle shows no score | adds a fifth reader (Olmo 32B) and a Qwen3-14B pair model, all inputs exist |

- [ntllm 0782](https://www.kaggle.com/code/posuto/ntllm-0782-huanansu-lb780-copy) has the same code as 0781 except the readers see up to 4 answers at once instead of 6. Its score is not shown either.
- Five readers in one run may come close to the 9-hour limit. Not checked.
- Kaggle staff confirmed that public weights and public community datasets may be used. Keep every author's credits.
- Many teams run these notebooks, so a copy alone can't reach the top, and the medal lines will rise.

**Submission 2 was sent on 25 December, about 23:15 IST.** Its check run passed in 1,758 seconds with internet off. The full run may come close to 9 hours.

**Submission 1 was sent on 25 December, about 20:41 IST.** Its check run passed in 515 seconds. It scored **0.775** (seen 26 December, 04:40 IST), place 407 of about 11,530, the same as the original notebook.

Saving a version of this notebook on Kaggle:
- Stay on the editor page until the save finishes. It is slow with 40 inputs. Early saves ended in a cancelled run and two 499 errors.
- Copies start with internet on, even when the Settings menu says it is off. Turn it off, reload the page, and check the menu again before saving. Kaggle refuses to submit a version saved with internet on, and fixing it means another test run.

## Checked on 28 December, 11:15 IST
- Our best is still 0.775, now place 1368 of about 11,860. On 26 December the same score was place 407.
- About 410 teams share a public notebook that scores **0.780**. It uses four group readers (Phi-4, Qwen3-14B, Mistral 24B, Gemma 4 31B) with **equal** weights of 0.209075. The idea is from [nomechka and team biba i boba](https://www.kaggle.com/code/nomechka/0-769-to-0-780-public-lb-four-equal-votes-study).
- Our combined notebook went the other way: a fifth reader (Olmo 32B), a pair reader and unequal weights. It scored **0.759**, and the unchanged five-reader copy (submission 2) timed out. Others also report that the Olmo reader does not help.
- Safest public version found: [ntl 0780 bicl4 eq guarded](https://www.kaggle.com/code/souvikdbiswas/ntl-0780-bicl4-eq-guarded), 0.780 on the board, stops itself at 8 h 40 min. It saves nothing between its small CPU model and the end of all four readers, so a slow disk can still cost a run.
- Kaggle disks have been slow for several people (20 MB/s instead of 264 in one report), and long notebooks time out.
- What people above 0.80 report: one at 0.801 scores each passage with all four open-weight models themselves (GLM 5.3, GLM 5.3 Flash, Kimi K3, Qwen 3.8 Max). One at 0.841 has about 44,000 passages of their own made with paid APIs. Single-answer readers trained by others lost about 0.008 on the board.
- Top 3 now needs 0.861.

## What we add
0. **Combine the two submissions.** Submission 1 ends with two steps for repeated authors in a prompt, submission 2 has more readers. Neither has both. This is the cheapest first change of our own.
   - Built with `src/build_combined.py`. **Submitted once on 26 December, about 00:58 IST** (build 3c42c96016). Its check run passed in 2,923 seconds with internet off.
   - The added steps need a prompt groups file that submission 2 never saves. The script adds that line, and prints a warning if the file is missing.
   - Speed fix: the public Mistral copy ran at 64 tokens per second on a T4. The hidden test has about 4,000 passages, so that reader alone would take about 2.7 hours, and our own 75-minute limit would have dropped it. It now computes in float16: 324 tokens per second in our check run, up from 71, with the same accuracy (0.868 on 53 training passages). That is about 32 minutes on the full test. Submission 2 was sent with the slow setting.
   - They can change at most 3.7% of answers (2.5% + 1.2%), so expect a small gain.
   - Time guard: valid answers are saved after every reader and stage, and the newest ones are used if the run crashes or reaches 8.5 hours. Submission 2 as sent has no such protection, so a slow run would score nothing.
   - `src/test_combined.py` checks each added step on its own, the reader loop with a broken reader, and the guard after a crash and a timeout.
1. **Our own group reader.** All five published readers come from one team, so a reader trained on different data adds something new. Models that read several answers to one prompt together gave the biggest recent gains (a third one: 0.764 to 0.769). Train one on Open Pool prompts that many of the 18 models answered, reading up to 6 at a time.
2. **The hard pairs.** Small specialists did not help our CPU models ([tests](reports/idea_tests.md)), so this now waits for a big reader. gemini-3.7-flash vs 3.8-flash, and claude-fable-5 vs glm-5.3 vs glm-5.3-flash. Most remaining errors are reported there.
3. **Honest validation.** Hold out whole prompts and score with 1 to 4 answers per prompt, like the hidden test. Full 18-answer groups give gains that vanish on the board.
4. **Adaptive blend.** A second model that sets the weights per passage was the only idea that helped in the [local tests](reports/idea_tests.md), +0.020 on weak models. It needs fair predictions from the big readers before it can be trusted.
5. **A strong team.** Top teams combine different data and models. A good reader of our own is what makes us worth merging with.

## Status on 1 January 2027
- **Place:** 2788 of about 12,500 with 0.775. First is 0.893, third 0.868, tenth 0.854, 49th 0.827.
- **Why we dropped:** a new public notebook scores 0.796. It adds a last "writer" model to the 0.785 pipeline. Several forks also measured 0.796, but some got only 0.77, so copy it unchanged.
- **Open question on it:** its writer adapter comes from a mirror, because the original dataset is gone. The hosts have not yet said whether that is fine for a final entry.
- **Submitted on 1 January, about 10:38 and 10:47 IST:** the 0.780 copy (version 2) and the 0.796 copy (version 1), both unchanged and with internet off. Both passed their check runs. Scores are pending; 3 submissions were left that day.
- **Check of the 0.796 copy:** 208 seconds, no timeout, same output as the author's run. The writer model read 28 of 36 check answers and got 0.893 right; the author's run read 35 and got 0.914.

## Our 27B group reader: first training result
- Qwen3.8-27B with a LoRA add-on (`src/reader27/`), 8 hours on a Kaggle TPU. 12,288 tokens per step ran out of memory, so it used 8,192. Speed was about 2,070 tokens a second; it finished 5,900 of 13,819 planned steps.
- Balanced accuracy on 4,805 fresh pool answers: **0.665**. On 540 held-out official answers: **0.715** after the last stage.
- The bar was 0.745 on fresh answers, so **it did not pass** and stays out as a reader of its own.
- It may still help a little inside a blend, because its errors could differ. That has to be measured before using it.

## Our own writer model: queued on 1 January
- Qwen3-14B-Base with a LoRA add-on (`src/writer14/`), in the same format as the public 0.796 writer, so it can take the same slot and remove the mirror question.
- Three stages: write each text after its author's name, tell the true author from similar ones, then the official training prompts.
- Checked on a tiny model before queueing: scores equal the official Qwen3 code to 0.00005, training runs, and the saved weights give the same scores in PyTorch.
- Data: 240,762 pool texts and 2,159 official ones for training; 540 official and 4,805 pool texts held out, no prompt shared with training.
- Private notebooks: `ntl-writer14-prep` (done) and `ntl-writer14-train` (version 1, waiting for a TPU). It also scores the public writer on the same held-out texts.
- **Rule:** use it only if it matches or beats the public writer there. The public one may have trained on some of those texts, so a near tie counts in our favour.

## Schedule
| Dates | Work | Done when |
|---|---|---|
| 25-26 Dec | Submit the 0.775 notebook unchanged, then the five-reader one | We see about 0.775 on the board, and know if five readers beat four |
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

## Does our 27B reader add to the four public readers? Running on 1 January

`src/reader27/fresh27.py`, private notebook `ntl-reader27-fresh` (2 x T4), on both parts of Aryan Awasthi's public
`ntl-frozen-features`. Fixed before looking: the groups in `read_together`, two reading orders, half plain and half centred head,
weight 0.4 next to four readers at 1. The run first repeats our official hold-out score in 4 bits and stops if it is below 0.68.
Results are also given without passages (and prompts) that are in the Open Pool, because the reader was trained on it.
Bar: mean gain above 0.005 and at least 240 of 300 draws won, on both parts. The scoring code reproduces the page's 0.833 and 0.663
for the four public readers.

**Newer set (2,532 passages), 1 January: no gain.** The 4-bit reader repeats the official hold-out (0.704). Alone it scores 0.626, the
four public readers score 0.663, and with our reader at the fixed weight 0.4 the mix scores 0.663 (mean gain +0.0003, 160 of 300 draws).
Weights 0.2 and 1.0 give -0.0015 and +0.0021. Choosing among all 18 models: +0.0030 (248 of 300), also below the bar. So the rule
(both sets) has failed whatever the first set says; the first set is still being read.
Correction: no newer passage is in the Open Pool, but about 78% of its prompts are. The prompt filter in the first run compared codes with words
and removed nothing; it is fixed and the saved readings will be scored again on CPU. In the first set, 3,883 of 6,486 passages are in
the pool (Aryan's page), so only the score without them counts there.

**Both sets, scored again without passages or prompts that are in the Open Pool** (weight 0.4, only models that occur):

| Set | Passages | Four public | With ours | Mean gain | Draws won |
|---|---|---|---|---|---|
| First | 2,591 | 0.8287 | 0.8325 | +0.0038 | 291 of 300 |
| Newer | 555 | 0.6318 | 0.6370 | +0.0049 | 223 of 300 |

A small gain on both, just under the bar (0.005 and 240) on both. Weight 1.0 gives +0.0076 on the first set and -0.0072 on the newer one,
so a higher weight is not safe. Decision: the 27B reader stays out of our submissions. At about 200 tokens/s on 2 x T4 it is also slow.

**0.780 copy: scored 0.780 on 1 January** (place 2,505 at 17:40 IST, from about 2,800).

## The 0.796 copy scored 0.770 (1 January)

The code was unchanged. It drops a reader that takes over 75 minutes, and if the run passes 8 h 45 min it returns the last complete earlier answer.
So its score depends on how fast the machine is. Another competitor reports 0.786 from the same unchanged notebook.
The hidden run gives no log, so a slow run is the likely cause, not a proven one.

Next candidate: the public 0.797 notebook by fjnulinweisong (peer rerank, no extra model passes, public inputs only). It has the same time limits,
so it can also score low. A private copy passed its short check and was submitted once at 20:13 IST on 1 January.
The other 0.797 notebook (omerfarukmerey) needs a private input, but its idea of reading close calls first is public:
the author reports 0.786 without it and 0.795 with it, one run each.

## The 0.797 copy also scored 0.770 (2 January)

Read at 06:06 IST on 2 January: 0.770, the same as the 0.796 copy. Best stays 0.780, place 2672.

- Two different writer notebooks got the same score on our account, about 0.026 below their authors' scores. A shared cause is plausible
  (a reader dropped for time, or an earlier checkpoint restored by the time guard), but it is not proven: hidden runs give no log and no run time.
- Chance is also possible. Others report 0.780 and 0.764 from one notebook, and 0.786 from the unchanged 0.796 notebook.
- The short check run only reads a few rows and ends at the first checkpoint, so it cannot show a time problem.

Next step to consider before any further writer copy is submitted: one full-length private run on training passages, about the size of the hidden test.
Its log would show which readers finish, which checkpoint is used and how long each stage takes. It would use up to about 9 GPU hours.
The close-calls-first writer queue should wait for that, because it cannot help if the writer stage is never reached.

## Full-length test of the 0.797 notebook (started 2 January)

Several public copies of the 0.796 and 0.797 notebooks show their authors' scores, so chance alone is a weaker explanation for our two 0.770 results.

Suspect, not proven: the 0.797 code drops any of its four main readers after 75 minutes. Its author's notes describe a 150-minute limit, but this version never sets it. A dropped reader only shows in the log, and scoring runs have no log.

- Private notebook `ntl-fulltest-0797`, built by `src/fulltest/build_notebook.py`. Only the data folder changes; every prediction step is the original.
- Test set: 3,912 labelled passages, 1 to 4 answers per request, 18 authors. 16 authors come from Aryan's newer passages. Claude Fable 5 and Gemini 3.7 Flash exist only in the training file, so the score is also reported without them.
- It saves every checkpoint and scores each one, so the log shows which readers finished, how long they took and what each later step adds.
- Same GPU type and software setting as our submitted copies. Not submitted.

If a reader is dropped: raise its limit, keep the total under 8 h 48 min, and test again before asking to submit.

### Progress at 13:00 IST, 2 January (run still going, no scores yet)

- **The dropped-reader suspect is ruled out for this run.** All four readers finished ("members failed: none"). Phi-4 took 29 min, Qwen3-14B 17, Mistral 21 and Gemma 45, all under the 75-minute limit.
- **New suspect: slow disk.** The GLM-5.3 step streams its weights from the Kaggle mount while it runs. At layer 16 it had been going for 3,353 s, of which 3,241 s was waiting for the disk, at about 0.02 GB/s.
- GLM has no time limit of its own, and the Kimi step after it also streams from the mount. Later steps (GPT check, ATLAS, Flash, sibling, writer, peer) only run if time is left. At 8 h 48 min the notebook falls back to the last finished checkpoint, without an error.
- Supporting report, not proof: a competitor in topic 773665 got 0.764 from a run of about 8 h 40 min and 0.780 from the same notebook later.
- Not known: how fast the disk was in our scoring runs, because those have no log.

Next: read the checkpoint scores when the run ends. If the later steps are cut off, give GLM and Kimi a time limit so the writer always runs, then test again. Ask before submitting.

### Result (run ended after 8 h 48 min, read at 21:00 IST, 2 January)

The later steps were cut off. The notebook stopped in the middle of Kimi and kept an earlier answer. GPT, ATLAS, Flash, the full sibling step, the writer and the peer step never ran.

| Checkpoint | Accuracy | Without the two authors taken from train.csv |
|---|---|---|
| 01 four readers and the 27B blend | 0.7674 | 0.7454 |
| 02 GLM | 0.7900 | 0.7701 |
| 03 sibling and typography | 0.7744 | 0.7546 |
| Final answer (03 plus two quick rules) | 0.7751 | 0.7557 |

- **Time:** readers 3.0 h, GLM 3.2 h (433 GB at about 0.04 GB/s), GLM Flash 0.9 h, then Kimi had 1.7 h and needs about 5 h at that disk speed.
- **Bulk copies were as slow:** three of the four reader models copied at about 30 MB/s with 32 readers at once. A different file loader would not fix this.
- **The drop at step 03 comes from our test set.** The typography rule changed 84 answers. In train.csv only 1 of 2,699 passages breaks the rule, so it stays; the outside passages do not follow it.
- This fits our two 0.770 scores, but does not prove the scoring runs were cut off too.

### Fix being tested

`src/fulltest/time_limits.py`, no prediction rule changes:

- Kimi starts only if, at the disk speed GLM had, it can end 75 minutes before the limit. It also has a hard stop.
- GLM has the same latest end time. If it is stopped, its child processes are stopped too and the base answer is kept.

Test started about 21:05 IST as version 2 of the private copy `0-797-fjnuslw-peer-rerank-no-extra-llm-passes` (same inputs plus Aryan's passages). Not submitted. Compare its final score with 0.7751.

Importing a notebook whose metadata has an empty input list clears the attached inputs. The builder now leaves that setting out.
