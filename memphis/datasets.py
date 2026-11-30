from pathlib import Path

import pandas as pd
import streamlit as st

from memphis.notebook import load_notebook

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "data" / "tables"
MAX_OPTIONS = 1000


def _missing(path: Path) -> None:
    st.error(f"Missing {path}. Run scripts/build_artifacts.py.")
    st.stop()


@st.cache_resource(max_entries=3)
def _table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / f"{name}.parquet"
    if not path.is_file():
        _missing(path)
    return pd.read_parquet(path)


@st.cache_resource(max_entries=3)
def load_stage(kind: str) -> pd.DataFrame:
    kind = kind.removeprefix("dataset_")
    if kind == "grid":
        return _table("dataset_grid")
    if kind == "raw":
        return _table("dataset_raw")
    d = _table(f"dataset_{kind}")
    if kind == "temporal":
        f = load_stage("raw").loc[d.index].copy()
        f["Offense Datetime"] = d["Offense Datetime"]
        f["YearMonth"] = d["YearMonth"]
        return f
    if kind == "clean":
        f = load_stage("raw").loc[d.index].copy()
        f["Offense Datetime"] = load_stage("temporal").loc[
            d.index, "Offense Datetime"
        ]
        f.columns = f.columns.str.strip().str.lower().str.replace(" ", "_")
        for col in d.columns:
            f[col] = d[col]
        return f
    if kind == "features":
        c = load_stage("clean")
        f = pd.concat(
            [c[["latitude", "longitude", "hour", "month", "is_daytime"]], d], axis=1
        )
        f["part_one_or_part_two"] = c["part_one_or_part_two"]
        return f
    if kind == "spatial":
        f = load_stage("clean").loc[d.index].copy()
        f["nibrs_offense_group"] = d["nibrs_offense_group"]
        f["y_km"] = d["y_km"]
        f["x_km"] = d["x_km"]
        return f
    if kind == "slices":
        f = load_stage("spatial").loc[d.index].copy()
        f["Slice"] = d["Slice"].to_numpy()
        f["dbscan_cluster"] = d["dbscan_cluster"].to_numpy()
        f["hdbscan_cluster"] = d["hdbscan_cluster"].to_numpy()
        return f
    raise KeyError(kind)


def _filter_widget(col: str, series: pd.Series, key: str):
    if pd.api.types.is_bool_dtype(series):
        return st.pills(
            col,
            [True, False],
            selection_mode="multi",
            default=[True, False],
            key=key,
        ), [True, False]
    if isinstance(series.dtype, pd.CategoricalDtype) and len(series.cat.categories) <= MAX_OPTIONS:
        return st.multiselect(col, list(series.cat.categories), key=key), None
    if pd.api.types.is_numeric_dtype(series):
        lo, hi = series.min(), series.max()
        if pd.isna(lo) or lo == hi:
            return None, None
        if pd.api.types.is_integer_dtype(series):
            return st.slider(
                col,
                min_value=int(lo),
                max_value=int(hi),
                value=(int(lo), int(hi)),
                key=key,
            ), (lo, hi)
        return st.slider(
            col,
            min_value=float(lo),
            max_value=float(hi),
            value=(float(lo), float(hi)),
            key=key,
        ), (lo, hi)
    if pd.api.types.is_datetime64_any_dtype(series):
        default = (series.min().date(), series.max().date())
        return st.date_input(
            col,
            value=default,
            min_value=default[0],
            max_value=default[1],
            key=key,
        ), default
    return st.text_input(col, key=key), None


def _apply_filters(frame: pd.DataFrame, picked: list[str], widgets: dict) -> pd.DataFrame:
    keep = pd.Series(True, index=frame.index)
    for col in picked:
        value, default = widgets[col]
        if value is None:
            continue
        series = frame[col]
        if pd.api.types.is_bool_dtype(series):
            if set(value) != set(default):
                keep &= series.isin(value)
        elif isinstance(series.dtype, pd.CategoricalDtype) and not isinstance(value, str):
            if value:
                keep &= series.isin(value)
        elif pd.api.types.is_numeric_dtype(series):
            if tuple(value) != default:
                keep &= series.between(value[0], value[1])
        elif pd.api.types.is_datetime64_any_dtype(series):
            bounds = value if isinstance(value, tuple) else (value,)
            bounds = [b for b in bounds if b is not None]
            if len(bounds) < 2 or tuple(bounds) == default:
                continue
            start = pd.Timestamp(bounds[0])
            end = pd.Timestamp(bounds[-1]) + pd.Timedelta(days=1)
            if series.dt.tz is not None:
                start = start.tz_localize(series.dt.tz)
                end = end.tz_localize(series.dt.tz)
            keep &= (series >= start) & (series < end)
        elif value:
            keep &= series.astype("string").str.contains(value, case=False, regex=False, na=False)
    return frame[keep]


def render_explorer() -> None:
    datasets = load_notebook()["datasets"]
    options = [entry["name"] for entry in datasets]
    info = {entry["name"]: entry for entry in datasets}
    selected = (
        st.segmented_control(
            "Dataset",
            options,
            format_func=lambda name: info[name]["label"],
            default=options[0],
            key="dataset",
            label_visibility="collapsed",
        )
        or options[0]
    )
    kind = info[selected]["kind"].removeprefix("dataset_")
    frame = load_stage(kind)

    new_columns = info[selected]["new_columns"]
    if new_columns:
        with st.container(horizontal=True):
            for col in new_columns:
                st.badge(col, icon=":material/add:", color="green")

    picked = st.multiselect(
        ":material/filter_list:",
        list(frame.columns),
        key=f"filter_cols_{kind}",
    )
    widgets = {}
    if picked:
        with st.container(border=True, horizontal=True, vertical_alignment="bottom"):
            for col in picked:
                widgets[col] = _filter_widget(col, frame[col], f"flt_{kind}_{col}")

    filtered = _apply_filters(frame, picked, widgets)

    st.caption(f"{len(filtered):,} / {len(frame):,}")
    st.dataframe(filtered, alt=info[selected]["label"])
