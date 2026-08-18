import pandas as pd
import matplotlib.pyplot as plt
import sys
from matplotlib.animation import FuncAnimation, PillowWriter


def filter_data_range(df: pd.DataFrame) -> pd.DataFrame:
    """parse ending timestamp args"""
    if len(sys.argv) == 2:
        end = int(sys.argv[1])
        df = df[df["timestamp"] <= end]

    elif len(sys.argv) == 3:
        start = int(sys.argv[1])
        end = int(sys.argv[2])

        df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]

    return df


if __name__ == "__main__":

    df = pd.read_csv("output.csv")
    df = filter_data_range(df)

    if df.empty:
        print("No data to visualize.")
        sys.exit(1)

    timestamps = sorted(df["timestamp"].unique())

    num_lanes = int(df["lane"].max()) + 1
    num_cars = df["car_id"].nunique()

    # Road limits
    xmin = df["position"].min() - 50
    xmax = df["position"].max() + 50

    fig, ax = plt.subplots(figsize=(12, 3))

    # Scatter plot
    scatter = ax.scatter(
        [],
        [],
        s=100,
        c=[],
        cmap="viridis",
        vmin=df["velocity"].min(),
        vmax=df["velocity"].max(),
    )

    # Lane configuration
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.75, num_lanes - 0.25)

    ax.set_yticks(range(num_lanes))
    ax.set_yticklabels([f"Lane {i}" for i in range(num_lanes)])

    ax.set_xlabel("Position (m)")
    ax.set_ylabel("Lane")

    # Draw road/lane markings
    for lane in range(num_lanes):
        ax.axhline(lane, linestyle="--", linewidth=0.8, alpha=0.5)

    # Car labels
    labels = [
        ax.text(0, 0, "", ha="center", va="bottom", fontsize=8) for _ in range(num_cars)
    ]

    # Animation update
    def update(frame_idx):

        t = timestamps[frame_idx]

        frame = df[df["timestamp"] == t]

        x = frame["position"].to_numpy()
        y = frame["lane"].to_numpy()
        velocity = frame["velocity"].to_numpy()

        # Update car positions
        scatter.set_offsets(list(zip(x, y)))

        # Update velocity colouring
        scatter.set_array(velocity)

        # Hide all labels first
        for label in labels:
            label.set_text("")

        # Update labels
        for label, (_, row) in zip(labels, frame.iterrows()):
            label.set_position((row["position"], row["lane"] + 0.12))

            label.set_text(str(int(row["car_id"])))

        ax.set_title(f"Traffic Simulation " f"(t={t}, cars={len(frame)})")

        return [scatter, *labels]

    # Write gif
    anim = FuncAnimation(fig, update, frames=len(timestamps), interval=100, blit=False)
    anim.save("traffic.gif", writer=PillowWriter(fps=10))

    print("Saved traffic.gif")
