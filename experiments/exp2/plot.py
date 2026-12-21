"""Figure 2: the paper's five-lane waterfall plot."""

from pathlib import Path
from typing import Mapping

import numpy as np

from . import CHECKPOINTS, POLICIES

COLORS = dict(zip(POLICIES, ("#707070", "#3299CC", "#B85C91", "#009E73", "#D55E00")))


def _step_pre_coordinates(
    x: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a right-endpoint discrete curve into explicit step vertices."""

    if x.ndim != 1 or values.ndim != 1 or x.shape != values.shape:
        raise ValueError("x and values must be equally sized one-dimensional arrays.")
    if x.size < 2:
        raise ValueError("A waterfall curve requires at least two points.")
    return np.repeat(x, 2)[:-1], np.repeat(values, 2)[1:]


def plot_waterfall(
    output_stem: Path,
    targets: np.ndarray,
    aggregate: Mapping[str, np.ndarray],
) -> None:
    """Render the five-policy main comparison as a 3-D waterfall summary."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.transforms import Bbox
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    class _WideAxes3D(Axes3D):
        """Use the requested rectangular panel instead of a forced square."""

        def apply_aspect(self, position=None) -> None:  # type: ignore[override]
            if position is None:
                position = self.get_position(original=True)
            self._set_position(position, "active")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    x = 100.0 * targets
    lane_positions = np.arange(len(POLICIES), dtype=np.float64)
    lane_labels = (
        "Random",
        "Largest-First",
        "CLIP/Byte",
        "Requirement/Byte",
        "PORTER",
    )
    line_widths = {
        "random": 1.7,
        "largest_first": 1.9,
        "clip_per_byte": 1.9,
        "dense_requirement_clip_per_byte": 2.1,
        "porter_dynamic": 3.3,
    }
    curtain_alphas = {
        "random": 0.075,
        "largest_first": 0.085,
        "clip_per_byte": 0.085,
        "dense_requirement_clip_per_byte": 0.095,
        "porter_dynamic": 0.115,
    }

    fig = plt.figure(figsize=(10.6, 4.75), facecolor="white")
    ax = _WideAxes3D(
        fig,
        rect=(0.035, 0.07, 0.875, 0.89),
        computed_zorder=False,
    )
    fig.add_axes(ax)
    ax.set_proj_type("ortho")

    for lane, policy in zip(lane_positions, POLICIES):
        color = COLORS[policy]
        z = 100.0 * aggregate[policy]
        step_x, step_z = _step_pre_coordinates(x, z)
        curtain_vertices = [
            (float(step_x[0]), 0.0),
            *(
                (float(x_value), float(z_value))
                for x_value, z_value in zip(step_x, step_z)
            ),
            (float(step_x[-1]), 0.0),
        ]
        curtain = PolyCollection(
            [curtain_vertices],
            facecolors=[color],
            edgecolors="none",
            alpha=curtain_alphas[policy],
        )
        ax.add_collection3d(curtain, zs=float(lane), zdir="y")
        ax.plot(
            step_x,
            np.full_like(step_x, lane),
            step_z,
            color=color,
            linewidth=line_widths[policy],
            alpha=1.0,
            zorder=10 + int(lane),
        )

    numeric_annotations: list[tuple[float, float, float, int, int]] = []

    # Sparse, pre-declared cross-sections reveal the ordering throughout the
    # curve without turning the 3-D summary into a dense annotation grid.
    for checkpoint_number, checkpoint in enumerate(CHECKPOINTS):
        checkpoint_index = int(np.searchsorted(targets, checkpoint, side="left"))
        checkpoint_x = 100.0 * float(targets[checkpoint_index])
        checkpoint_values = np.asarray(
            [100.0 * float(aggregate[policy][checkpoint_index]) for policy in POLICIES],
            dtype=np.float64,
        )
        ax.plot(
            np.full_like(lane_positions, checkpoint_x),
            lane_positions,
            checkpoint_values,
            color="#303030",
            linewidth=0.85 + 0.13 * checkpoint_number,
            linestyle=(0, (3.0, 2.5)),
            alpha=0.58 + 0.10 * checkpoint_number,
            zorder=30 + checkpoint_number,
        )
        for lane_number, (lane, policy, value) in enumerate(
            zip(
                lane_positions,
                POLICIES,
                checkpoint_values,
            )
        ):
            color = COLORS[policy]
            ax.plot(
                (checkpoint_x, checkpoint_x),
                (lane, lane),
                (0.0, value),
                color=color,
                linewidth=0.52,
                alpha=0.13,
                zorder=5,
            )
            ax.scatter(
                [checkpoint_x],
                [lane],
                [value],
                s=24.0 if policy == "porter_dynamic" else 16.0,
                color=color,
                edgecolors="white",
                linewidths=0.55,
                depthshade=False,
                zorder=35,
            )
            numeric_annotations.append(
                (
                    checkpoint_x,
                    float(lane),
                    float(value),
                    checkpoint_number,
                    lane_number,
                )
            )

    # Direct labels sit on their corresponding ridges; categorical y-axis
    # labels otherwise appear detached under an oblique 3-D projection.
    label_target = 0.075
    label_index = int(np.searchsorted(targets, label_target, side="left"))
    label_x = 100.0 * float(targets[label_index])
    for lane, policy, label in zip(
        lane_positions,
        POLICIES,
        lane_labels,
    ):
        color = COLORS[policy]
        label_z = 100.0 * float(aggregate[policy][label_index])
        ax.text(
            label_x,
            lane,
            min(label_z + 2.8, 108.0),
            label,
            color=color,
            fontsize=7.5,
            fontweight="bold" if policy == "porter_dynamic" else "semibold",
            ha="left",
            va="bottom",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.62,
            },
            zorder=50,
        )

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-0.35, float(len(POLICIES)) - 0.55)
    ax.set_zlim(0.0, 110.0)
    ax.set_xticks(np.arange(0.0, 101.0, 20.0))
    ax.set_yticks(lane_positions)
    ax.set_yticklabels(("",) * len(lane_positions))
    ax.set_zticks(np.arange(0.0, 101.0, 20.0))
    ax.set_xlabel("Payload Bytes Offloaded (%)", labelpad=10)
    ax.set_ylabel("")
    ax.set_zlabel("")
    fig.text(
        0.972,
        0.53,
        "Relative mRecall@3 (% of Keep-All)",
        rotation=90,
        fontsize=10.5,
        ha="center",
        va="center",
    )
    ax.tick_params(axis="x", pad=1.5)
    ax.tick_params(axis="y", length=0.0, pad=0.0)
    ax.tick_params(axis="z", pad=2.0)
    ax.view_init(elev=21.5, azim=-57.0)
    ax.set_box_aspect((2.20, 1.05, 0.94))

    pane_color = (0.965, 0.965, 0.965, 0.72)
    ax.xaxis.set_pane_color(pane_color)
    ax.yaxis.set_pane_color(pane_color)
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"].update(
            {"color": (0.79, 0.79, 0.79, 0.42), "linewidth": 0.55}
        )

    # Project labels into screen space so their offsets remain visually
    # consistent across depth lanes.  Alternating left/right placement keeps
    # adjacent checkpoints apart, while a narrow white halo prevents the
    # dashed cross-sections or colored ridges from running through digits.
    import matplotlib.patheffects as path_effects
    from mpl_toolkits.mplot3d import proj3d

    fig.canvas.draw()
    projection = ax.get_proj()
    for (
        checkpoint_x,
        lane,
        value,
        checkpoint_number,
        lane_number,
    ) in numeric_annotations:
        projected_x, projected_y, _ = proj3d.proj_transform(
            checkpoint_x,
            lane,
            value,
            projection,
        )
        place_left = checkpoint_number % 2 == 0
        horizontal_offset = -7.0 if place_left else 7.0
        vertical_offset = 5.0 + 1.6 * (lane_number % 2)
        annotation = ax.annotate(
            f"{value:.0f}",
            xy=(projected_x, projected_y),
            xytext=(horizontal_offset, vertical_offset),
            textcoords="offset points",
            color="#242424",
            fontsize=7.1,
            ha="right" if place_left else "left",
            va="bottom",
            annotation_clip=False,
            zorder=60,
        )
        annotation.set_path_effects(
            [
                path_effects.Stroke(
                    linewidth=2.35,
                    foreground="white",
                    alpha=0.96,
                ),
                path_effects.Normal(),
            ]
        )

    # Match the paper's crop (PDF points); keep the original projection and labels.
    crop = Bbox.from_bounds(35.44 / 72, 63.24 / 72, 715.2 / 72, 227.25 / 72)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=400, bbox_inches=crop, facecolor="white"
    )
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches=crop, facecolor="white")
    plt.close(fig)
