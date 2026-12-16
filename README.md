# Word Embeddings · Learning Neighbours

## Can two words become neighbours without appearing together?

Apple and pear can both be ripe and sweet. A word vector should record this shared behaviour even when the two names never form a training pair.

Choose a word to inspect its three closest neighbours. At the start those neighbours reflect random initial values.

## What data is available?

Twelve target words across fruit, instruments and transport. Each has four group-specific contexts and two shared contexts. This creates 72 word–context pairs over 26 vocabulary entries.

[Source or background reading — Skip-gram paper](https://arxiv.org/abs/1301.3781)

## How the experiment works

1. Give each word eight small random values. Multiply its row by a second matrix to score possible contexts.
2. Apply softmax and penalise low probability on the observed context. Differentiate both matrices by hand.
3. Normalise the twelve target vectors and rank their pairwise cosine scores, excluding each word itself.

For target i and context j the loss is minus log P(j | i). The derivative of the score vector is predicted probability minus the one-hot context. Repeated targets accumulate several contributions before each update.

The colour map is a 12 × 12 cosine matrix. A high value means the vectors point in a similar direction. The diagonal is always one, so it cannot count as a successful neighbour.

## Run the code

Start with [analyse.py](analyse.py). The entry point builds the experiment, scores each setting and sends the measurements to [report.py](report.py). [Tests](test_analysis.py) check the method and the saved evidence offline.

The experiment runs offline after dependency installation. The recorded run used Python 3.14. Hardware and numerical libraries can change training results slightly.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

## How to read the results

- **Loss** — Average negative log probability of each context, in nats. Lower is better.
- **Same group** — Targets whose single closest neighbour is in the same group, out of twelve.
- **Top 3 cosine** — Mean cosine over three closest neighbours per target.

| Updates | Loss | Same group | Top 3 cosine |
| --- | --- | --- | --- |
| 1 | 3.2618 | 6 | 0.42 |
| 30 | 2.2723 | 12 | 0.887 |
| 180 | 1.797 | 12 | 0.975 |

**After 180 updates all twelve nearest neighbours belonged to the intended group.** The same check got six right after one update. Compare the emerging square blocks with the early scattered similarities.

![Cosine similarity between learned vectors](results/view-2.png)

The diagonal compares each word with itself. Nearest neighbours exclude the diagonal. The three groups are a diagnostic on training vocabulary.

Compare figures — [1](results/view-0.png) · [30](results/view-1.png) · [180](results/view-2.png)

### Two examples at updates 180

**apple**  
plum 0.982, peach 0.981, pear 0.939  
Training contexts · sweet, ripe, fruit, eat

**pear**  
plum 0.973, peach 0.959, apple 0.939  
Training contexts · sweet, ripe, fruit, eat

[Full measurements](results/comparison.csv) · [Summary](results/summary.json) · [Examples, chart data and available training traces](results/evidence.json)

## Limits

These categories were deliberately built into the training contexts. This is a mechanism demonstration on known words.
