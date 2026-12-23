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

## Scope

This release covers the matched English placement studies, the sentence-order intervention, the DROP mention-order control and the 48-story comparison. The [coverage log](data/coverage.json) records 50 completed batches of the extension and lists 19 unavailable batches. Earlier responses and subsequent targeted checks are stored separately from those totals. [File digests](SHA256SUMS) identify the published inputs and outputs.
