"""Build Walmart trend scores and assign them to mapped products.

Score model: S = .60 * Google regional growth + .30 * social popularity
                 + .10 * demographic affinity.
"""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
GOOGLE_FILE = ROOT / "walmart_google_trends_56d_us (1).csv"
SOCIAL_FILE = ROOT / "walmart_social_media_synthetic_56d.csv"
DEMOGRAPHIC_FILE = ROOT / "walmart_demographic_trends_synthetic_56d.csv"
PRODUCT_FILE = ROOT / "walmart_products_master data.xlsx"

WEIGHTS = {"google": 0.60, "social": 0.30, "demographic": 0.10}


def read_simple_xlsx(path: Path) -> pd.DataFrame:
    """Read the first worksheet of this values-only product workbook.

    This avoids requiring openpyxl just to score the supplied workbook.  Use
    pandas.read_excel instead if the source later contains formulas or a more
    complex workbook layout.
    """
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as book:
        shared_root = ET.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(node.itertext()) for node in shared_root.findall("x:si", ns)]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))

    rows = []
    for row in sheet.findall(".//x:sheetData/x:row", ns):
        values = []
        for cell in row.findall("x:c", ns):
            value = cell.find("x:v", ns)
            raw = "" if value is None else value.text
            values.append(shared[int(raw)] if cell.get("t") == "s" and raw else raw)
        rows.append(values)
    return pd.DataFrame(rows[1:], columns=rows[0])


def social_signal(social: pd.DataFrame, google: pd.DataFrame) -> pd.DataFrame:
    """Aggregate platforms by topic/window and calculate social growth.

    When a prior-window total is zero or unavailable, a comparable percentage
    cannot be calculated, so the recent post total is used as current
    popularity, as specified in the model description.
    """
    social = social.copy()
    social["post_count"] = social["total_matching_posts"].combine_first(
        social["posts_retrieved"]
    ).fillna(0)
    window_totals = (
        social.groupby(["trend_topic", "window_start", "window_end"], as_index=False)["post_count"]
        .sum()
    )

    periods = google[["trend_topic", "previous_start", "previous_end", "recent_start", "recent_end"]]
    previous = periods.merge(
        window_totals,
        left_on=["trend_topic", "previous_start", "previous_end"],
        right_on=["trend_topic", "window_start", "window_end"],
        how="left",
    )[["trend_topic", "post_count"]].rename(columns={"post_count": "previous_post_count"})
    recent = periods.merge(
        window_totals,
        left_on=["trend_topic", "recent_start", "recent_end"],
        right_on=["trend_topic", "window_start", "window_end"],
        how="left",
    )[["trend_topic", "post_count"]].rename(columns={"post_count": "recent_post_count"})

    result = periods[["trend_topic"]].copy()
    result[["previous_post_count", "recent_post_count"]] = pd.concat(
        [previous["previous_post_count"], recent["recent_post_count"]], axis=1
    ).fillna(0)
    prior = result["previous_post_count"]
    current = result["recent_post_count"]
    result["social_growth_pct"] = np.where(
        prior > 0, 100 * (current - prior) / prior, current
    )
    result["social_signal_type"] = np.where(prior > 0, "growth_pct", "recent_post_count")
    return result


def demographic_signal(demographic: pd.DataFrame, google: pd.DataFrame) -> pd.DataFrame:
    """Average valid age/sex affinity ratios in the same recent 28-day period."""
    recent_dates = google[["trend_topic", "recent_start", "recent_end"]]
    matched = demographic.merge(
        recent_dates,
        left_on=["trend_topic", "window_start", "window_end"],
        right_on=["trend_topic", "recent_start", "recent_end"],
        how="inner",
    )
    return (
        matched.groupby("trend_topic", as_index=False)["affinity_ratio"]
        .mean()
        .rename(columns={"affinity_ratio": "demographic_affinity_ratio"})
    )


def S_scores(google: pd.DataFrame, social: pd.DataFrame, demographic: pd.DataFrame) -> pd.DataFrame:
    """Loop through trend topics and calculate the requested weighted score S."""
    social_scores = social_signal(social, google)
    demographic_scores = demographic_signal(demographic, google)

    # The score refers to the recent Google 28-day period; this is the shared
    # primary key used to merge regional, social, and demographic signals.
    merged = google.rename(
        columns={"recent_start": "period_start", "recent_end": "period_end"}
    ).merge(social_scores, on="trend_topic", how="left").merge(
        demographic_scores, on="trend_topic", how="left"
    )
    merged[["growth_pct", "social_growth_pct", "demographic_affinity_ratio"]] = merged[
        ["growth_pct", "social_growth_pct", "demographic_affinity_ratio"]
    ].fillna(0)

    scores = []
    for topic, topic_rows in merged.groupby("trend_topic", sort=False):
        for _, row in topic_rows.iterrows():
            score = (
                WEIGHTS["google"] * row["growth_pct"]
                + WEIGHTS["social"] * row["social_growth_pct"]
                + WEIGHTS["demographic"] * row["demographic_affinity_ratio"]
            )
            scores.append((row.name, topic, score))
    score_frame = pd.DataFrame(scores, columns=["_row", "trend_topic", "S_score"]).set_index("_row")
    merged["S_score"] = score_frame["S_score"]
    merged["trend_rank"] = merged["S_score"].rank(ascending=False, method="dense").astype(int)
    return merged.sort_values(["trend_rank", "trend_topic"])


def main() -> None:
    google = pd.read_csv(GOOGLE_FILE)
    social = pd.read_csv(SOCIAL_FILE)
    demographic = pd.read_csv(DEMOGRAPHIC_FILE)
    trend_scores = S_scores(google, social, demographic)
    products = read_simple_xlsx(PRODUCT_FILE)
    product_scores = products.merge(
        trend_scores[["trend_topic", "period_start", "period_end", "S_score", "trend_rank"]],
        on="trend_topic",
        how="left",
    )

    trend_scores.to_csv(ROOT / "walmart_trend_topic_scores.csv", index=False)
    product_scores.to_csv(ROOT / "walmart_product_trend_scores.csv", index=False)
    print(f"Wrote {len(trend_scores):,} topic scores and {len(product_scores):,} product scores.")


if __name__ == "__main__":
    main()
