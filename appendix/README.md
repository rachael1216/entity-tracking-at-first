# Initial and final locations in 48 stories

[Table A14 (PDF)](Table_A14.pdf) compares free answers from three people and four language models. All three people and Tülu 3 8B answered every final question correctly. For both questions together the scores were 142/144 and 21/48, respectively.

Each story describes one move. Twelve stories fall in each of four conditions. The opening pairs objects with boxes locally (C) or by parallel lists ending in *respectively* (L). The story contains either two objects (pair) or three (triple). Each story occurs in one condition. Three university students gave informed consent and answered the same 96 questions independently, without access to the answer key or model outputs. The 144 human pairs reuse 48 stories.

## Counts and scoring

The [aggregate counts](reader_counts.csv) contain four condition rows and their total for each source. The human rows pool all three readers. The separate eight-story order experiment is outside this sample.

A valid response names one distinct room among *bedroom*, *hall*, *kitchen* and *study*. Case and repetition of the same room do not matter. Invalid responses count as errors. The model outputs are greedy generations. Tülu used FP16 on the two-object stories and FP32 on the three-object stories.

| Field | Definition |
| --- | --- |
| pairs | One pair consists of the two questions about one story for one reader or model. |
| initial, final | Correct answers at each time. |
| both | Pairs with both answers correct. The percentage divides this count by pairs. |
| repeated | Pairs giving the destination for both times. |
| invalid | Responses without a unique room, out of twice the number of pairs. |
| invalid_first, invalid_final | Invalid answers by question. |
| wrong_room_first | Initial answers naming a room other than the origin or destination, regardless of the final answer. |

## Reproduction

Run `python3 verify.py` to sum the four conditions for each source and compare the reconstructed table with [the printed rows](all_readers.tex). The calculation uses only the Python standard library. Run `tectonic -C Table_A14.tex` to typeset the [standalone table](Table_A14.tex). The three horizontal rules come from booktabs. The shaded cells mark the comparison at perfect final accuracy.

This release contains aggregate counts only. The scripts check the published arithmetic. The underlying response sheets remain private. Provider identifiers are credited in [the artwork notice](marks/NOTICE.txt).
