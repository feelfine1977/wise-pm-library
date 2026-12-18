"""Inline display for heatmaps built from the BPIC'19 notebook data."""

import matplotlib as mpl
import matplotlib.pyplot as plt


def save_heatmap_pdf(figure, path, *, pad_inches=.04):
    """Write vector geometry and selectable text from the same figure shown inline."""
    with mpl.rc_context({"pdf.fonttype": 42}):
        figure.savefig(path, format="pdf", bbox_inches="tight", pad_inches=pad_inches)


def display_vector_figure(figure):
    """Display a live Matplotlib figure as SVG with a PNG fallback for viewers."""
    from IPython.core.pylabtools import print_figure
    from IPython.display import display

    try:
        with mpl.rc_context({"svg.fonttype": "none"}):
            svg = print_figure(figure, fmt="svg")
        png = print_figure(figure, fmt="png", base64=True)
        display({"image/svg+xml": svg, "image/png": png}, raw=True)
    finally:
        plt.close(figure)
