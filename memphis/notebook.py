import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from memphis.figures import FIGURES

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "data" / "notebook.json"
TABLES_DIR = ROOT / "data" / "tables"


def _missing(path: Path) -> None:
    st.error(f"Missing {path}. Run scripts/build_artifacts.py.")
    st.stop()


@st.cache_data
def load_notebook() -> dict:
    if not NOTEBOOK_PATH.is_file():
        _missing(NOTEBOOK_PATH)
    return json.loads(NOTEBOOK_PATH.read_text())


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / f"{name}.parquet"
    if not path.is_file():
        _missing(path)
    return pd.read_parquet(path)


def _escape_tildes(source: str) -> str:
    parts = re.split(r"(`+[^`]*`+)", source)
    return "".join(
        part if part.startswith("`") else part.replace("~", "\\~") for part in parts
    )


def _render_figure(name: str, values: dict) -> None:
    fig = FIGURES[name](load_table(name), values)
    title = fig.layout.title.text
    st.plotly_chart(
        fig,
        theme=None,
        alt=title if isinstance(title, str) and title else name,
        width="content" if fig.layout.width else "stretch",
    )


def render_cells(indices: list[int]) -> None:
    notebook = load_notebook()
    values = notebook["values"]
    cells = notebook["cells"]
    for index in indices:
        cell = cells[index]
        if cell["cell_type"] == "markdown":
            st.markdown(_escape_tildes(cell["source"]))
            continue
        for output in cell["outputs"]:
            kind = output["type"]
            if kind == "text":
                st.code(output["text"], language=None)
            elif kind == "table":
                st.dataframe(load_table(output["name"]))
            elif kind == "figure":
                _render_figure(output["name"], values)


def render_figures() -> None:
    notebook = load_notebook()
    values = notebook["values"]
    for cell in notebook["cells"]:
        for output in cell["outputs"]:
            if output["type"] == "figure":
                _render_figure(output["name"], values)
