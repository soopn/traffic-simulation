import pandas as pd
import matplotlib.pyplot as plt
import sys
from matplotlib.animation import FuncAnimation, PillowWriter

if __name__ == "__main__":

    # Load CSV
    df = pd.read_csv("output.csv")

    if len(sys.argv) == 2:
        df = df[df["timestamp"] <= int(sys.argv[1])]

    if len(sys.argv) == 3:
        start = int(sys.argv[1])
        end = int(sys.argv[2])

        df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]

    # Get unique timestamps
    timestamps = sorted(df["timestamp"].unique())

    # Road limits
    xmin = df["position"].min() - 50
    xmax = df["position"].max() + 50

    fig, ax = plt.subplots(figsize=(12, 2))

    scatter = ax.scatter([], [], s=100)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    ax.set_xlabel("Position (m)")
    ax.set_title("Traffic Simulation")

    # Optional: label cars
    labels = [
        ax.text(0, 0, "", ha="center", va="bottom", fontsize=8)
        for _ in range(df["car_id"].nunique())
    ]

    def update(frame_idx):
        t = timestamps[frame_idx]

        frame = df[df["timestamp"] == t]

        x = frame["position"].to_numpy()
        y = [0] * len(x)

        scatter.set_offsets(list(zip(x, y)))

        for label, (_, row) in zip(labels, frame.iterrows()):
            label.set_position((row["position"], 0.1))
            label.set_text(int(row["car_id"]))

        ax.set_title(f"Traffic Simulation (t={t})")

        return [scatter, *labels]

    anim = FuncAnimation(fig, update, frames=len(timestamps), interval=100, blit=False)

    anim.save("traffic.gif", writer=PillowWriter(fps=10))

    print("Saved traffic.gif")
