# tiny helper: rebuild data.csv from the trade map html dump in this folder

import os

from data_io import DATA_CSV_NAME, DEFAULT_HTML_NAME, read_trade_map_html, write_data_csv


def main() -> None:
    base = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(base, DEFAULT_HTML_NAME)
    out_path = os.path.join(base, DATA_CSV_NAME)
    if not os.path.isfile(html_path):
        raise SystemExit(f"Missing input file: {html_path}")
    df = read_trade_map_html(html_path)
    write_data_csv(df, out_path)
    print(f"Wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
