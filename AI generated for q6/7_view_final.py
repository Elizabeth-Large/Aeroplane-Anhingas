import json

import matplotlib.pyplot as plt

IN = "final.json"


def main():
    with open(IN) as f:
        data = json.load(f)

    fig, ax = plt.subplots(figsize=(12, 7))
    for i, (run, points) in enumerate(data.items()):
        if points:
            _, xs, ys = zip(*points)
            ax.plot(xs, ys, "-o", ms=3, lw=1.2, color=plt.cm.tab20(i % 20), label=run)

    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.grid(alpha=0.3)
    ax.legend(title="run", ncol=2, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()