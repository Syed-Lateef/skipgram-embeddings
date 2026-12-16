"""Full-softmax skip-gram, including manual gradients for both weight matrices."""

import numpy as np
from report import softmax, run, save

GROUPS = [
    ["apple", "pear", "peach", "plum"],
    ["violin", "flute", "piano", "drum"],
    ["train", "ferry", "tram", "bus"],
]
CONTEXT = [
    ["sweet", "ripe", "fruit", "eat"],
    ["music", "play", "tune", "sound"],
    ["ride", "travel", "ticket", "station"],
]


def main():
    words = sum(GROUPS + CONTEXT, []) + ["new", "good"]
    # Each target shares four category clues and two general neighbours.
    pairs = [
        (words.index(w), words.index(c))
        for group, context in zip(GROUPS, CONTEXT)
        for w in group
        for c in context + ["new", "good"]
    ]
    x, y = np.array(pairs).T
    rng = np.random.default_rng(3)
    A, B = rng.normal(0, 0.2, (len(words), 8)), rng.normal(0, 0.2, (8, len(words)))
    history = []
    runs = []
    for step in range(1, 181):
        p = softmax(A[x] @ B)

        g = (p - np.eye(len(words))[y]) / len(y)
        dA = np.zeros_like(A)
        np.add.at(dA, x, g @ B.T)
        B -= 1.6 * A[x].T @ g
        A -= 1.6 * dA
        history.append(-np.log(softmax(A[x] @ B)[np.arange(len(x)), y]).mean())
        if step not in (1, 30, 180):
            continue
        U = A[:12] / np.linalg.norm(A[:12], axis=1, keepdims=True)
        sim = U @ U.T
        order = np.argsort(-sim, axis=1)[:, 1:4]
        examples = [
            [
                words[j],
                ", ".join(f"{words[k]} {sim[j,k]:.3f}" for k in ks),
                "Training contexts · " + ", ".join(CONTEXT[j // 4]),
            ]
            for j, ks in enumerate(order)
        ]
        loss = history[-1]
        runs.append(
            run(
                str(step),
                [
                    round(loss, 4),
                    sum(j // 4 == k // 4 for j, k in enumerate(order[:, 0])),
                    round(
                        float(
                            np.mean(
                                [sim[j, k] for j, ks in enumerate(order) for k in ks]
                            )
                        ),
                        3,
                    ),
                ],
                "Cosine similarity between learned vectors",
                sim,
                words[:12],
                words[:12],
                examples,
                "The diagonal compares each word with itself. Nearest neighbours exclude the diagonal. The three groups are a diagnostic on training vocabulary.",
                history,
            )
        )
    save(["Updates", "Loss", "Same group", "Top 3 cosine"], runs)


if __name__ == "__main__":
    main()
