import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

BLUE, ORANGE, AQUA, CRITICAL = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("div_red_blue", ["#e34948", "#f0efec", "#2a78d6"])
PAGE = (11.69, 8.27)
SPIKE_LABEL_X = 5.3


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
        "font.size": 9, "legend.frameon": False, "figure.dpi": 110,
    })


def _page_title(fig: plt.Figure, title: str, takeaway: str) -> None:
    fig.text(0.04, 0.955, title, fontsize=15, weight="bold", color=INK)
    fig.text(0.04, 0.92, takeaway, fontsize=10, color=INK_2)


def fig_missing_per_column(train_pct: pd.Series, test_pct: pd.Series, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PAGE)
    cols = train_pct.sort_values().index
    y = np.arange(len(cols))
    ax.barh(y + 0.2, train_pct[cols], 0.36, color=BLUE, label="train")
    ax.barh(y - 0.2, test_pct[cols], 0.36, color=ORANGE, label="test")
    for yi, col in zip(y, cols):
        ax.text(train_pct[col] + 0.02, yi + 0.2, f"{train_pct[col]:.2f}%", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, cols)
    ax.set_xlabel("% of rows missing")
    ax.legend(loc="lower right")
    fig.subplots_adjust(left=0.2, top=0.86, bottom=0.08)
    _page_title(fig, title, "Only the 15 sensor columns have gaps, each 1.2 - 1.6%. Test matches train. "
                           "IDs, events, categoricals, timestamps and ambient_index are complete.")
    return fig


def _obs_vs_expected(ax: plt.Axes, observed: pd.Series, expected: pd.Series, xlabel: str) -> None:
    x = observed.index.to_numpy()
    ax.bar(x - 0.2, observed.to_numpy(), 0.4, color=BLUE, label="observed")
    ax.bar(x + 0.2, expected.reindex(x).to_numpy(), 0.4, color=MUTED, label="if independent")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count (log)")
    ax.legend()


def fig_missing_structure(per_row_obs: pd.Series, per_row_exp: pd.Series, runs_obs: pd.Series,
                          runs_exp: pd.Series, jaccard: pd.DataFrame, rate_by_severity: pd.Series,
                          title: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=PAGE)
    _obs_vs_expected(axes[0, 0], per_row_obs, per_row_exp, "sensors missing in the same row")
    axes[0, 0].set_title("Rows rarely lose several sensors at once")
    _obs_vs_expected(axes[0, 1], runs_obs, runs_exp, "consecutive missing events (load_reading)")
    axes[0, 1].set_title("Gaps are single events, not outages")
    im = axes[1, 0].imshow(jaccard.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1)
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks(range(len(jaccard)), jaccard.index, fontsize=6)
    axes[1, 0].grid(False)
    axes[1, 0].set_title("Column overlap of gaps (Jaccard): ~0.01 everywhere")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.04)
    axes[1, 1].bar(rate_by_severity.index.astype(str), 100 * rate_by_severity.to_numpy(), color=BLUE, width=0.6)
    axes[1, 1].set_ylim(0, 100 * rate_by_severity.max() * 1.15)
    axes[1, 1].set_xlabel("severity")
    axes[1, 1].set_ylabel("% rows with any gap")
    axes[1, 1].set_title("Weak drift with severity (Cramer's V = 0.01)")
    fig.subplots_adjust(top=0.84, bottom=0.1, hspace=0.6, wspace=0.3)
    _page_title(fig, title, "Missing cells behave as independent coin flips per cell (MCAR), "
                           "with a negligible tilt toward high-severity events.")
    return fig


def _range_plot(ax: plt.Axes, df: pd.DataFrame, cols: list[str], spikes: pd.DataFrame) -> None:
    for i, col in enumerate(cols):
        q = df[col].quantile([0, 0.001, 0.01, 0.99, 0.999, 1])
        ax.plot([q[0.001], q[0.999]], [i, i], color=MUTED, lw=1.2)
        ax.plot([q[0.01], q[0.99]], [i, i], color=BLUE, lw=6, solid_capstyle="butt")
        ax.scatter([q[0], q[1]], [i, i], color=CRITICAL, s=14, zorder=3)
        ax.text(SPIKE_LABEL_X, i, f"{spikes.loc[col, 'pct_local_spike']:.1f}% spikes", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.set_xlim(-4, 7)
    ax.set_xlabel("value   (bar = 1st-99th pct, line = 0.1-99.9 pct, dots = min / max)")
    ax.set_title("Core sits near 0-1; tails reach -3 to +5")


def _trace_plot(ax: plt.Axes, trace: pd.DataFrame, col: str, spike_mask: pd.Series) -> None:
    ax.plot(trace["event_index"], trace[col], color=BLUE, lw=1.4)
    hit = trace[spike_mask]
    ax.scatter(hit["event_index"], hit[col], color=CRITICAL, s=36, zorder=3, label="local spike (> 4 MAD from neighbours)")
    ax.scatter(trace.loc[trace[col].isna(), "event_index"], np.full(trace[col].isna().sum(), trace[col].min()),
               marker="x", color=MUTED, s=22, label="missing")
    ax.set_xlabel("event index")
    ax.set_ylabel(col)
    ax.legend(loc="upper right")
    ax.set_title(f"One sequence ({trace['sequence_id'].iloc[0]}): spikes are isolated and revert immediately")


def fig_nonsense_values(df: pd.DataFrame, cols: list[str], spikes: pd.DataFrame, residual: pd.Series,
                        mad_threshold: float, trace: pd.DataFrame, trace_col: str,
                        trace_spikes: pd.Series, title: str) -> plt.Figure:
    fig = plt.figure(figsize=PAGE)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], top=0.84, bottom=0.09, hspace=0.55, wspace=0.3, left=0.14, right=0.97)
    _range_plot(fig.add_subplot(grid[0, 0]), df, cols, spikes)
    ax = fig.add_subplot(grid[0, 1])
    z = residual.dropna()
    z = (z - z.median()) / ((z - z.median()).abs().median() * 1.4826)
    ax.hist(z, bins=200, range=(-25, 25), color=BLUE)
    ax.set_yscale("log")
    for sign in (-1, 1):
        ax.axvline(sign * mad_threshold, color=CRITICAL, lw=1, ls="--")
    ax.set_xlabel("deviation from neighbours, in MADs")
    ax.set_ylabel("count (log)")
    ax.set_title("Narrow core plus a flat, symmetric outlier tail")
    _trace_plot(fig.add_subplot(grid[1, :]), trace, trace_col, trace_spikes)
    _page_title(fig, title, "About 1.5% of every raw reading is an isolated, symmetric spike unrelated to events. "
                           "No sentinels, stuck sensors, duplicates or timestamp faults.")
    return fig


def _signal_bars(ax: plt.Axes, lag1: pd.Series, anova_f: pd.Series, noise_f_threshold: float) -> None:
    order = anova_f.sort_values().index
    log_f = np.log10(anova_f[order])
    colors = [CRITICAL if anova_f[col] < noise_f_threshold else BLUE for col in order]
    y = np.arange(len(order))
    ax.barh(y, log_f, color=colors, height=0.6)
    for yi, col in zip(y, order):
        ax.text(max(log_f[col], 0) + 0.1, yi, f"lag-1 r = {lag1[col]:.2f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(y, order, fontsize=8)
    ax.axvline(np.log10(noise_f_threshold), color=MUTED, ls="--", lw=1)
    ax.set_xlim(-0.5, 5.6)
    ax.set_xlabel("log10 ANOVA F vs next event   (text: lag-1 autocorrelation)")
    ax.legend(handles=[Patch(color=BLUE, label="carries next-event signal"),
                       Patch(color=CRITICAL, label="no signal: drop")], loc="lower right")
    ax.set_title("Predictive signal per column")


def fig_redundancy(corr: pd.DataFrame, lag1: pd.Series, anova_f: pd.Series, noise_f_threshold: float,
                   title: str) -> plt.Figure:
    fig, (ax_corr, ax_sig) = plt.subplots(1, 2, figsize=PAGE, width_ratios=[1.2, 1])
    im = ax_corr.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax_corr.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax_corr.set_yticks(range(len(corr)), corr.index, fontsize=7)
    ax_corr.grid(False)
    ax_corr.set_title("Correlation: two probe pairs, four telemetry channels orthogonal")
    fig.colorbar(im, ax=ax_corr, fraction=0.04)
    _signal_bars(ax_sig, lag1, anova_f, noise_f_threshold)
    fig.subplots_adjust(top=0.84, bottom=0.22, wspace=0.55, left=0.14, right=0.97)
    _page_title(fig, title, "temp / vibration probes duplicate each other (r = 0.61 / 0.80). "
                           "telemetry_ch_1-4 are pure noise: F ~ 1 against the next event.")
    return fig


def fig_imputation(benchmark: pd.DataFrame, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=PAGE)
    values = benchmark.to_numpy(dtype=float)
    im = ax.imshow(values, cmap=SEQUENTIAL, vmin=0.4, vmax=1.2)
    ax.set_xticks(range(benchmark.shape[1]), benchmark.columns, rotation=20, ha="right")
    ax.set_yticks(range(benchmark.shape[0]), benchmark.index)
    ax.grid(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if values[i, j] > 0.8 else INK)
    fig.colorbar(im, ax=ax, fraction=0.03, label="RMSE / column std  (lower is better, 1.0 = mean)")
    ax.set_title("Recovery error on 2% randomly hidden observed cells")
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.18, right=0.95)
    _page_title(fig, title, "Causal rolling median of the last 3 events recovers readings best among leak-free methods. "
                           "telemetry channels cannot be imputed and should not be.")
    return fig


def _tile(fig: plt.Figure, x: float, y: float, value: str, label: str) -> None:
    fig.text(x, y, value, fontsize=22, weight="bold", color=INK)
    fig.text(x, y - 0.05, label, fontsize=9, color=INK_2)


def fig_summary(tiles: list[tuple[str, str]], takeaways: list[str], title: str) -> plt.Figure:
    fig = plt.figure(figsize=PAGE)
    fig.text(0.05, 0.9, title, fontsize=20, weight="bold", color=INK)
    fig.text(0.05, 0.86, "EventFlow train / test CSVs. Numbers from the training set unless stated.", fontsize=10, color=INK_2)
    for i, (value, label) in enumerate(tiles):
        _tile(fig, 0.05 + (i % 4) * 0.235, 0.72 - (i // 4) * 0.17, value, label)
    fig.text(0.05, 0.42, "Takeaways for the team", fontsize=13, weight="bold", color=INK)
    for i, line in enumerate(takeaways):
        fig.text(0.07, 0.37 - i * 0.05, f"{i + 1}.  {line}", fontsize=10, color=INK)
    return fig


def save_pdf(figures: list[plt.Figure], path) -> None:
    with PdfPages(path) as pdf:
        for fig in figures:
            pdf.savefig(fig)


PORTRAIT = (8.27, 11.69)


def _text_block(fig: plt.Figure, y: float, heading: str, body: str) -> float:
    fig.text(0.06, y, heading, fontsize=10, weight="bold", color=INK)
    lines = [wrapped for para in body.split("\n") for wrapped in textwrap.wrap(para, 118) or [""]]
    fig.text(0.06, y - 0.022, "\n".join(lines), fontsize=8, color=INK_2, va="top", linespacing=1.45)
    return y - 0.022 - 0.0165 * len(lines) - 0.03


def fig_explained_page(image_path, title: str, blocks: dict[str, str]) -> plt.Figure:
    fig = plt.figure(figsize=PORTRAIT)
    fig.text(0.06, 0.965, title, fontsize=14, weight="bold", color=INK)
    ax = fig.add_axes([0.06, 0.56, 0.88, 0.39])
    ax.imshow(plt.imread(image_path))
    ax.axis("off")
    y = 0.53
    for heading, body in blocks.items():
        y = _text_block(fig, y, heading, body)
    return fig


def fig_text_page(title: str, blocks: dict[str, str]) -> plt.Figure:
    fig = plt.figure(figsize=PORTRAIT)
    fig.text(0.06, 0.94, title, fontsize=16, weight="bold", color=INK)
    y = 0.89
    for heading, body in blocks.items():
        y = _text_block(fig, y, heading, body)
    return fig
