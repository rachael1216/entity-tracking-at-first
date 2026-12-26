# Before Either Move: Event Order and Mention Order in Entity Tracking

Ruiqi Liu, Yanlan Kang and William Cheng-Chung Chu

[Project page](https://rachael1216.github.io/entity-tracking-at-first/) · [Reader table, archival A14](appendix/Table_A14.pdf) · [Reader counts](appendix/reader_counts.csv) · [Eight cases](results/original.csv) · [Data guide](data/README.md)

## When the same wrong room means different things

A book leaves the kitchen, visits the bedroom and ends up in the study. Alex says that the book went to the study after it went to the bedroom. Asked where it was before either move, all three models give the bedroom in this example. Asked where it was between moves, Qwen and Tülu give the bedroom again. FLAN gives the study.

| Model | Before either move | Between moves | Opposed preferences |
|---|---:|---:|---:|
| FLAN-large | 429 | 296 | 430 / 512 |
| Qwen 7B | 433 | 882 | 0 / 512 |
| Tülu 8B | 55 | 983 | 0 / 512 |

Each of 1,024 passages mentions the later visit first. We count how often the earlier visit wins among four rooms. It is wrong for the opening and correct for the interval between moves. FLAN and Qwen give the earlier visit for the opening on 152 passages in common. Asked about the interval, FLAN gives that room on 74 of those passages and Qwen on 147.

The last column asks a different question. Within each of 512 openings we average both assignments of rooms. Does the earlier visit outrank the later one on the opening question but lose on the intervening question? A different room can still win both times.

Changing the question to “prior to either move” preserves 425 of FLAN’s 430 reversals. Recasting “X after Y” as “Before X, Y” leaves 0 reversals in 512 openings. Reversed clock times yield 13. In all 430 original cases the intervening question now favours the earlier visit. In 374 the opening question continues to favour that visit. The two moves retain their printed order and the visits retain their times in the recast sentence. The connective changes along with the event that the main clause describes.

Across all four arrangements of connective and clause, FLAN’s mean preference on the opening question follows the earlier visit. On the intervening question it follows the main clause. Qwen and Tülu favour the earlier visit on the intervening question with both reverse wordings. A rule combining the connective with clause position can itself recover event order in these sentences. Better performance on one interval can obscure a loss on another. With Tülu, recasting raises correct intervening replies from 983 to 1,004 but reduces correct final replies from 925 to 414.

[Design](analysis/syntax26/PLAN.md) · [Data guide](analysis/syntax26/README.md) · [Paired data](analysis/syntax26/paired.csv) · [Results](analysis/syntax26/summary.json) · [Same passages](analysis/syntax26/shared.json) · [Verification](analysis/syntax26/verify.py)

## Which visit comes first?

A book starts in the kitchen. It goes to the study at nine and the bedroom at eleven. Asked where the book was before either move, FLAN-T5-large gives the study. Tell the eleven o’clock visit first and it gives the bedroom. Only the telling has changed.

We independently vary which room the object visits first and which move the text describes first. Each question has the same correct answer under either telling. We ask about the time before either move, between the two moves and at the end.

| Wording | First visit gains, forward | Last visit gains, reverse | Both later answers right, forward | Both later answers right, reverse |
|---|---:|---:|---:|---:|
| Clock times | 512 | 441 | 329 | 17 |
| Before and after | 512 | 49 | 474 | 185 |

The middle two columns count openings out of 512. A gain is a positive mean logit margin over the other visit across both assignments of rooms. The last two columns count passages out of 1,024 with both the intervening and the final room correct. A change of rank between the two visits need not change the winning room.

Under reverse narration with after, the initial question favours the earlier event while the intervening question favours the first mention in 430 of the same 512 openings. With times of day this happens in only 13. The paired difference is 81.45 percentage points (frame interval 75.59 to 86.72). These are directions of the margin between the two visits. The full four-way choices follow these respective roles across all four versions in 17 connective openings and no clock opening. This intersection was examined after the runs.

In the original chronological texts, 233 passages have an initial answer naming the first stop and both subsequent answers correct. Holding the encoder and the decoder state after block 18 fixed, we block attention to one destination colour. Blocking the first repairs one passage. Blocking the second repairs two, including the same one. The shared case began with a tie. In the 230 cases with unique baseline winners, blocking the first repairs none.

[Same-opening contrasts](analysis/chron26/contrasts.csv) · [Design](analysis/chron26/PLAN.md) · [Data dictionary](analysis/chron26/README.md) · [5,120 passages](analysis/chron26/trials.csv) · [Estimates](analysis/chron26/summary.json) · [Tie checks](analysis/chron26/checks.json) · [Raw outputs](analysis/chron26/out/)

## When the story follows the itinerary

Across 512 original openings the first stop won both room decisions for FLAN in 115 cases, Qwen in six and Tülu in two. Requiring the final answer also to be correct twice leaves 86, three and two. Only eleven of these 86 FLAN openings are in the earlier 86 one-move changes. The [paired score analysis](reanalysis/README.md) describes both comparisons.

[All 39 openings](analysis/roles26/cases39.csv) · [Input texts and code](analysis/roles26/) · [Model outputs](analysis/roles26/out/) · [Summary](analysis/roles26/summary.json) · [Paired orders](analysis/roles26/paired.csv)

Of 512 list openings, 39 fit a first-stop account under both initial questions and a last-stop account under the final question. Each fit requires 18 correct predictions of the model’s behaviour, including 12 errors. Of the original 39, 38 recur with the same FLAN weights on a T4. Neither Qwen2.5-7B-Instruct nor Tülu 3 8B meets the full criterion. The 39 openings come from 21 frames. Five also belong to the separate 86 one-move rewrites below.

On the 78 passages in which the object moves twice, FLAN gives the first stop and last stop on all 78, Qwen on ten and Tülu on ten. Only FLAN repeats this answer pair in both orders within this sample. Across the full 512 openings the counts for both orders are 86, three and two. These counts concern the explicit before and end questions alone.

Exchanging a single decoder state between questions at the midpoint never reverses both of FLAN’s choices on the same passage. At block 18 the two choices trade places on 38 passages. Qwen also reverses 28 of 35 originally correct pairs at block 21. A late state can transmit an answer preference whether the original answers were right or wrong. With two local donors differing only in the original pairing, Tülu transfers the starting room while preserving the final answer on 18 passages at block 24. Seventeen had already been right. One first-stop error, opening 01710 in order 1, shows the complete repair.

The primary free-response score counts only a unique room. A separate lookup uses the passage itself to resolve a bare box name. On FLAN all 958 such final boxes give the correct room, compared with 139 of 449 initial boxes. For Tülu, restricting the initial question to the opening improves strict free-response pairs from 395 to 563. With box lookup it reduces correct pairs from 904 to 666. The [method notes](analysis/roles26/README.md) distinguish planned tests from additional analyses.

## Earlier one-move contrast

A ring moves from the bedroom to the study. Asked where it was *at first*, one model chooses the study. Another chooses the hall, where the cup has been all along. Both can give the right box and room separately. The choice between two wrong answers tells us which facts about the story survived the question.

## Reproduce the analysis

Use Python 3.12 and NumPy. No model weights, credentials or GPU are needed.

```sh
python -m pip install -r requirements.txt
python -B replay.py
```

The script rebuilds the paired estimates, the error counts and the comparison of two orders of room descriptions. It checks all four model rows in Table A14 from the generated answers and reconciles the pooled human row with the four condition totals. The original response sheets remain private.

| Question | Source | Output |
| --- | --- | --- |
| Does a change in wording reverse the two scores? | [estimates.py](analysis/estimates.py) | [summary.json](results/summary.json) |
| Which room replaces the initial one? | [attribution.py](analysis/attribution.py) | [lost_joint.csv](results/lost_joint.csv) |
| Which passages meet the same conditions for two models? | [opportunities.py](analysis/opportunities.py) | [shared_questions.csv](results/shared_questions.csv) |
| What changes when two sentences trade places? | [map_analysis.py](analysis/map_analysis.py) | [contrasts.csv](results/contrasts.csv) |
| Which competitors exchange rank? | [map_margins.py](analysis/map_margins.py) | [margins.csv](results/margins.csv) |
| What does a perfect final score conceal? | [readers.py](analysis/readers.py) | [Appendix](appendix/README.md) |

## Reader comparison

The standalone reader table keeps its original file name, A14. The same pooled data appear as Table A6 in the present manuscript.

Three university students gave informed consent and answered independently, blind to the answer key and model outputs. The sample contains 48 distinct stories, each read by all three students. The separate eight-story order intervention has model responses only.

[Download the standalone table and editable LaTeX](Table_A14.zip). The [verification script](appendix/verify.py) checks all published count rows using only the Python standard library.

## GLM-4 9B

[Paired decisions](results/glm_paired.csv) · [Transitions and intervals](results/glm_summary.json) · [Which room was named?](results/glm_roles.csv)

Of the 86 rewrites on which FLAN-large shifted from two correct answers to two mentions of the destination, GLM-4 passes all eight component checks on 83. Only two reproduce the shift. On the complete set of 512 pairs, 461 pass all component checks. Among these, 17 change in the predicted direction and two in reverse.

## Matched questions

The three readers and Tülu 3 all recovered every final room on the 48 stories. The readers gave both correct rooms on 142 of 144 trials and Tülu on 21 of 48. The [paired analysis](results/paired.json) resamples stories within four conditions. A uniform T4 run reproduced all 48 three-object answers from the original CPU run.

In a separate [three-line task](results/placement_lines.json), both Qwen 7B and Tülu recorded both correct placements on the same 45 trials. Qwen gave the destination on the initial question 16 times and Tülu did so zero times. The [9B free answers](results/glm_answers.json) use the same 48 stories as the readers in a separate evaluation.

## What does *final* modify?

Qwen originally wrote both correct placement records but named the destination on 16 of the 45 shared initial questions. We supplied the same two records and independently varied their order and the answer heading. On the 16 errors in chronological order, replacing *Final Answer* with *Answer* changed all 16 initial choices to the right room without changing any final choice. In reverse order, the destination won 11 initial questions under *Final Answer* and one under *Answer*. These are FP32 room rankings on a Colab CPU. The 16 cases come from five frames. The T4 and CPU agreed on all 244 comparisons, covering the initial question for all 45 stories and both questions on the 16 original errors under all four formats.

On all 45 questions with the two records supplied, the T4 run gave 16 destination errors in chronological order and 15 in reverse under *Final Answer*. Reversal corrected five and introduced four. Under *Answer* the corresponding counts were zero and one. Replacing *Initial* and *Final* as well with *Start* and *End* left four reverse-order errors, all list variants of a single frame. On 45 further frames, changing just the heading restored the initial room in at least one order for 30, with no losses.

In free generation, Qwen reproduced all 90 original replies. Changing the heading to *Answer* in chronological order restored 15 of the 16 initial rooms, ten with both records unchanged. Three previously correct answers went wrong. Qwen now followed its own initial record on all 45 questions, including the four on which the record described a different object. Each of the four named the first object's box and room.

Does *Final Answer* require a record also called *Final*? Keeping the heading and calling the record *Last* instead cut the original 16 errors to four. All four involved two moves in two frames. The mean heading effect fell from 33.3 to 7.8 percentage points. [Record label comparison](data/fields/LABELS.md)

The [data dictionary](data/fields/README.md) distinguishes the original replies, fresh generations, fixed-record decisions, and the separate frame sample. [Analysis](analysis/score_fields.py) · [45 stories side by side](results/cases45.csv) · [All decisions](results/field_cases.csv) · [Paired contrasts](results/field_results.json)

## Scope

This release covers the matched English placement studies, the sentence-order intervention, the DROP mention-order control and the 48-story comparison. The [coverage log](data/coverage.json) covers all 69 batches of the extension (194,688 prompts). Earlier responses and subsequent targeted checks are stored separately from those totals. [File digests](SHA256SUMS) identify the published inputs and outputs.
