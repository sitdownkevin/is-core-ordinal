"""Publication figures with a common nine-category rating scale."""

import numpy as np
from matplotlib.figure import Figure


def plot(matrix, dim, output):
    title = {"ta": "Theory application", "te": "Theory extension"}[dim]
    fig = Figure(figsize=(6.2, 5.6), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="Blues" if dim == "ta" else "BuGn", vmin=0)
    for i, j in np.ndindex(9, 9):
        n = matrix[i][j]
        ax.text(
            j,
            i,
            str(n),
            color="white" if image.norm(n) > 0.58 else "#233447",
            ha="center",
            va="center",
            fontsize=9,
        )
    labels = [f"{1 + i / 2:.1f}" for i in range(9)]
    ax.set_xticks(range(9), labels)
    ax.set_yticks(range(9), labels)
    ax.set(xlabel="Model rating", ylabel="Human rating", title=title)
    fig.colorbar(image, ax=ax, shrink=0.77, label="Number of articles")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"confusion_matrix_{dim}.{suffix}", dpi=300)
