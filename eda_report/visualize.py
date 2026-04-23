"""Visualization functions built on matplotlib and seaborn."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from eda_report.load import detect_column_types


def plot_histograms(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    output_dir: str = "output",
    figsize: tuple[int, int] = (12, 10),
) -> str:
    """Plot histograms with KDE overlay for numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list[str] or None
        Numeric columns to plot.  Auto-detected when ``None``.
    output_dir : str
        Directory to save the figure.
    figsize : tuple[int, int]
        Figure dimensions (width, height).

    Returns
    -------
    str
        Path to the saved PNG file.
    """
    if columns is None:
        col_types = detect_column_types(df)
        columns = col_types["numeric"]

    if not columns:
        raise ValueError("No numeric columns available to plot.")

    n_cols = min(3, len(columns))
    n_rows = int(np.ceil(len(columns) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, columns):
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(col)
            continue
        sns.histplot(series, kde=True, ax=ax, edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel("")

    # Hide unused subplots
    for ax in axes_flat[len(columns):]:
        ax.set_visible(False)

    fig.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = str(output_path / "histograms.png")
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close("all")
    return save_path


def plot_boxplots(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    output_dir: str = "output",
    figsize: tuple[int, int] = (12, 6),
) -> str:
    """Plot box plots for numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list[str] or None
        Numeric columns to plot.  Auto-detected when ``None``.
    output_dir : str
        Directory to save the figure.
    figsize : tuple[int, int]
        Figure dimensions (width, height).

    Returns
    -------
    str
        Path to the saved PNG file.
    """
    if columns is None:
        col_types = detect_column_types(df)
        columns = col_types["numeric"]

    if not columns:
        raise ValueError("No numeric columns available to plot.")

    n_cols = min(4, len(columns))
    n_rows = int(np.ceil(len(columns) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, columns):
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(col)
            continue
        sns.boxplot(y=series, ax=ax)
        ax.set_title(col)
        ax.set_ylabel("")

    for ax in axes_flat[len(columns):]:
        ax.set_visible(False)

    fig.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = str(output_path / "boxplots.png")
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close("all")
    return save_path


def plot_correlation_heatmap(
    df: pd.DataFrame,
    method: str = "pearson",
    output_dir: str = "output",
    figsize: tuple[int, int] = (8, 6),
) -> str:
    """Plot a correlation heatmap with annotations.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    method : str
        Correlation method: ``"pearson"`` (default), ``"spearman"``, or
        ``"kendall"``.
    output_dir : str
        Directory to save the figure.
    figsize : tuple[int, int]
        Figure dimensions (width, height).

    Returns
    -------
    str
        Path to the saved PNG file.
    """
    col_types = detect_column_types(df)
    numeric_cols = col_types["numeric"]

    if not numeric_cols:
        raise ValueError("No numeric columns available for correlation.")

    corr = df[numeric_cols].corr(method=method)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"{method.capitalize()} Correlation Heatmap")
    fig.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = str(output_path / "correlation_heatmap.png")
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close("all")
    return save_path


def plot_scatter_matrix(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    output_dir: str = "output",
    figsize: tuple[int, int] = (12, 10),
) -> str:
    """Plot a scatter matrix (pairplot) for numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list[str] or None
        Numeric columns to include.  Auto-detected when ``None``.
    output_dir : str
        Directory to save the figure.
    figsize : tuple[int, int]
        Figure dimensions (width, height).

    Returns
    -------
    str
        Path to the saved PNG file.
    """
    if columns is None:
        col_types = detect_column_types(df)
        columns = col_types["numeric"]

    if not columns:
        raise ValueError("No numeric columns available to plot.")

    data = df[columns].copy()
    # Coerce any non-numeric columns
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    g = sns.pairplot(data, diag_kind="kde", plot_kws={"alpha": 0.6, "s": 30})
    g.fig.set_size_inches(figsize)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = str(output_path / "scatter_matrix.png")
    g.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close("all")
    return save_path


def plot_categorical_bars(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    output_dir: str = "output",
    figsize: tuple[int, int] = (10, 6),
) -> str:
    """Plot value-count bar charts for categorical columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list[str] or None
        Categorical columns to plot.  Auto-detected when ``None``.
    output_dir : str
        Directory to save the figure.
    figsize : tuple[int, int]
        Figure dimensions (width, height).

    Returns
    -------
    str
        Path to the saved PNG file.
    """
    if columns is None:
        col_types = detect_column_types(df)
        columns = col_types["categorical"]

    if not columns:
        raise ValueError("No categorical columns available to plot.")

    n_cols = min(2, len(columns))
    n_rows = int(np.ceil(len(columns) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes_flat, columns):
        value_counts = df[col].value_counts()
        if value_counts.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(col)
            continue
        colors = sns.color_palette("viridis", n_colors=len(value_counts))
        bars = ax.bar(value_counts.index.astype(str), value_counts.values, color=colors, edgecolor="white")
        ax.set_title(col)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=45)

    for ax in axes_flat[len(columns):]:
        ax.set_visible(False)

    fig.tight_layout()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path = str(output_path / "categorical_bars.png")
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close("all")
    return save_path


def generate_all_plots(
    df: pd.DataFrame, output_dir: str = "output"
) -> dict[str, str]:
    """Generate all standard EDA plots and return a mapping of name to path.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    output_dir : str
        Directory to save the figures.

    Returns
    -------
    dict[str, str]
        Mapping from plot name (e.g. ``"histograms"``) to saved file path.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    result: dict[str, str] = {}

    try:
        result["histograms"] = plot_histograms(df, output_dir=output_dir)
    except (ValueError, Exception) as exc:
        result["histograms"] = f"error: {exc}"

    try:
        result["boxplots"] = plot_boxplots(df, output_dir=output_dir)
    except (ValueError, Exception) as exc:
        result["boxplots"] = f"error: {exc}"

    try:
        result["correlation_heatmap"] = plot_correlation_heatmap(df, output_dir=output_dir)
    except (ValueError, Exception) as exc:
        result["correlation_heatmap"] = f"error: {exc}"

    try:
        result["scatter_matrix"] = plot_scatter_matrix(df, output_dir=output_dir)
    except (ValueError, Exception) as exc:
        result["scatter_matrix"] = f"error: {exc}"

    try:
        result["categorical_bars"] = plot_categorical_bars(df, output_dir=output_dir)
    except (ValueError, Exception) as exc:
        result["categorical_bars"] = f"error: {exc}"

    return result
