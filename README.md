# When Entity Trackers Give the Destination Twice

Ruiqi Liu, Yanlan Kang and William Cheng-Chung Chu

[Project page](https://rachael1216.github.io/entity-tracking-at-first/) · [Table A14](appendix/Table_A14.pdf) · [Reader counts](appendix/reader_counts.csv) · [Eight cases](results/original.csv) · [Data guide](data/README.md)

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
