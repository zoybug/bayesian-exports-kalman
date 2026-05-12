# read trade map "xls" (really html) or plain data.csv

from __future__ import annotations

import os

import pandas as pd

YEARS = list(range(2005, 2025))
YEAR_COLUMNS = [f"Exported value in {yr}" for yr in YEARS]

DEFAULT_HTML_NAME = "Trade_Map_-_List_of_exporters_for_the_selected_product_(All_products).xls"
DATA_CSV_NAME = "data.csv"


def read_trade_map_html(path: str) -> pd.DataFrame:
    # trade map exports a fake excel file; pandas finds the main grid by id
    tables = pd.read_html(path, attrs={"id": "ctl00_PageContent_MyGridView1"})
    if not tables:
        raise ValueError(f"No grid table found in {path}")
    df = tables[0].copy()
    expected = ["Exporters"] + YEAR_COLUMNS
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in parsed table.")
    for c in YEAR_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def write_data_csv(df: pd.DataFrame, out_path: str) -> None:
    # first line is a title row because the old notebook used skiprows=1
    title = "ITC Trade Map export (auto-generated; first row skipped by loader)"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="latin1", newline="") as f:
        f.write(title + "\n")
    df.to_csv(out_path, mode="a", index=False, encoding="latin1")


def load_dataframe(base_dir: str, *, regenerate_csv: bool = False) -> pd.DataFrame:
    # prefer data.csv; otherwise parse the html export and cache a csv next to it
    csv_path = os.path.join(base_dir, DATA_CSV_NAME)
    html_path = os.path.join(base_dir, DEFAULT_HTML_NAME)

    if os.path.isfile(csv_path) and not regenerate_csv:
        df = pd.read_csv(csv_path, encoding="latin1", skiprows=1)
        for c in YEAR_COLUMNS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    elif os.path.isfile(html_path):
        df = read_trade_map_html(html_path)
        write_data_csv(df.copy(), csv_path)
    else:
        raise FileNotFoundError(
            f"Neither {DATA_CSV_NAME} nor {DEFAULT_HTML_NAME} found in {base_dir}"
        )

    if "Exporters" not in df.columns:
        raise ValueError("Column 'Exporters' missing after load.")
    missing_y = [c for c in YEAR_COLUMNS if c not in df.columns]
    if missing_y:
        raise ValueError(f"Missing year columns: {missing_y}")
    return df


def exports_array_and_frame(base_dir: str, *, regenerate_csv: bool = False):
    # (countries x years) array plus dataframe with world row stripped
    df = load_dataframe(base_dir, regenerate_csv=regenerate_csv)
    df_c = df[df["Exporters"] != "World"].copy().reset_index(drop=True)
    arr = df_c[YEAR_COLUMNS].to_numpy(dtype=float)
    if arr.shape[1] < 4:
        raise ValueError("Need at least 4 year columns for 3-step ahead targets.")
    return arr, df_c
