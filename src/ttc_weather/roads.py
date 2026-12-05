"""
Road conditions from Toronto Open Data, for explaining why snow hurts buses and streetcars.

  collisions()      every police-reported traffic collision, 2014 onward (Toronto Police Service
                    Annual Statistical Report), with hour, location and severity flags
  snow_requests()   311 service requests about snow and ice (road plowing and salting, sidewalks,
                    bus stops, intersections), 2014 onward, with time, ward and postal area
  hourly()          both counted per hour, ready to join to the delay panel on `hour`

Collisions are published once a year, so the latest months may be missing (NaN, not zero).
Road restrictions and plow positions are published live only, with no history, so they are not
included.
"""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import pandas as pd

from .core import CKAN, TZ, _cache, _get

COLLISIONS_ID = "police-annual-statistical-report-traffic-collisions"
SR_ID = "311-service-requests-customer-initiated"
SNOW_CATEGORIES = [  # first match wins; request names changed over the years
    ("road_plow", r"road plow|road plough|plowed snowbank|plow damage|plough damage|"
                  r"snow at intersection|windrow"),
    ("road_salt", r"road salting|road - sanding|\broad\b.*\b(?:salt|sand)|\bicy road"),
    ("bus_stop", r"bus stop.*(?:\bsnow|\bic[ey]\b|salt)"),
    ("sidewalk", r"(?:sidewalk|walkway|laneway|school zone).*(?:\bsnow|salt|sand|\bic[ey]\b)|"
                 r"(?:\bsnow|\bic[ey]\b).*(?:sidewalk|walkway|laneway)|failure to clear snow"),
    ("other_snow", r"\bsnow|\bic[ey]\b|\bsalt|\bplow|\bplough"),
]


def _resources(pkg):
    return _get(CKAN, params={"id": pkg}, timeout=60).json()["result"]["resources"]


def collisions(refresh=False) -> pd.DataFrame:
    path = _cache("roads", "collisions.parquet")
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    url = next(r["url"] for r in _resources(COLLISIONS_ID) if r["name"].endswith("4326.csv"))
    cols = ["OCC_DATE", "OCC_HOUR", "DIVISION", "FATALITIES", "INJURY_COLLISIONS", "FTR_COLLISIONS",
            "PD_COLLISIONS", "HOOD_158", "LONG_WGS84", "LAT_WGS84", "PEDESTRIAN", "BICYCLE"]
    c = pd.read_csv(io.BytesIO(_get(url, timeout=900).content), usecols=cols, low_memory=False)
    # OCC_DATE is local midnight stored as a UTC epoch in milliseconds
    day = pd.to_datetime(c["OCC_DATE"], unit="ms", utc=True).dt.tz_convert(TZ).dt.tz_localize(None).dt.floor("D")
    out = pd.DataFrame({"hour": day + pd.to_timedelta(c["OCC_HOUR"].fillna(0).astype(int), unit="h")})
    out["lat"] = c["LAT_WGS84"].where(c["LAT_WGS84"] != 0).astype("float32")
    out["lon"] = c["LONG_WGS84"].where(c["LONG_WGS84"] != 0).astype("float32")
    yes = lambda s: s.astype(str).str.upper().eq("YES")  # noqa: E731
    out["fatal"] = pd.to_numeric(c["FATALITIES"], errors="coerce").fillna(0).gt(0)
    out["injury"] = yes(c["INJURY_COLLISIONS"])
    out["fail_to_remain"] = yes(c["FTR_COLLISIONS"])
    out["property_damage"] = yes(c["PD_COLLISIONS"])
    out["pedestrian"] = yes(c["PEDESTRIAN"])
    out["bicycle"] = yes(c["BICYCLE"])
    out["division"] = c["DIVISION"].astype("category")
    out["hood_158"] = c["HOOD_158"].astype(str).astype("category")
    out = out.sort_values("hour").reset_index(drop=True)
    out.to_parquet(path, index=False)
    return out


def _snow_category(t: pd.Series) -> pd.Series:
    t = t.str.lower()
    out = pd.Series(pd.NA, index=t.index, dtype="string")
    for name, pat in SNOW_CATEGORIES:
        out = out.mask(out.isna() & t.str.contains(pat, regex=True, na=False), name)
    return out


def snow_requests(start_year=2014, refresh=False) -> pd.DataFrame:
    path = _cache("roads", f"snow311_{start_year}.parquet")
    if path.exists() and not refresh:
        s = pd.read_parquet(path)  # re-categorise, so rule changes apply without a download
        cat = _snow_category(s["request_type"].astype("string"))
        return s[cat.notna()].assign(category=cat[cat.notna()].astype("category")).reset_index(drop=True)
    frames = []
    for r in _resources(SR_ID):
        m = re.search(r"(20\d\d)", r["name"])
        digits = m.group(1) if m else ""
        if r["format"].upper() != "ZIP" or not digits or int(digits) < start_year:
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(_get(r["url"], timeout=600).content))
        except Exception as e:  # noqa: BLE001
            print(f"311 {digits}: download failed ({type(e).__name__}); skipped")
            continue
        for name in z.namelist():
            if not name.lower().endswith((".csv", ".txt")):
                continue
            d = pd.read_csv(z.open(name), encoding_errors="replace", on_bad_lines="skip", engine="python",
                            dtype=str)
            d.columns = [c.strip() for c in d.columns]
            d = d.rename(columns={"First 3 Chars of Postal Code": "fsa", "Service Request Type": "request_type",
                                  "Creation Date": "created", "Ward": "ward"})
            if "request_type" not in d or "created" not in d:
                print(f"311 {name}: unexpected columns {list(d.columns)[:10]}; skipped")
                continue
            cat = _snow_category(d["request_type"].astype("string"))
            d = d.loc[cat.notna(), ["created", "request_type", "ward", "fsa"]].assign(category=cat[cat.notna()])
            frames.append(d)
    s = pd.concat(frames, ignore_index=True)
    s["created"] = pd.to_datetime(s["created"].str.slice(0, 19), errors="coerce")
    s = s.dropna(subset=["created"])
    s["hour"] = s["created"].dt.floor("h")
    for c in ("request_type", "ward", "fsa", "category"):
        s[c] = s[c].astype("category")
    s = s.sort_values("created").reset_index(drop=True)
    s.to_parquet(path, index=False)
    return s


def hourly(start="2014-01-01", end=None, refresh=False) -> pd.DataFrame:
    """Hourly citywide counts of collisions and snow/ice 311 requests (local time)."""
    c, s = collisions(refresh), snow_requests(int(str(start)[:4]), refresh)
    end = pd.Timestamp(end).floor("h") if end else max(c["hour"].max(), s["hour"].max())
    idx = pd.date_range(pd.Timestamp(start), end, freq="h", name="hour")
    out = pd.DataFrame(index=idx)
    g = c.groupby("hour")
    out["collisions"] = g.size()
    for f in ("injury", "pedestrian", "fatal"):
        out[f"collisions_{f}"] = g[f].sum()
    # collisions are published annually: hours after the last published day are unknown, not zero
    last = c["hour"].max().floor("D") + pd.Timedelta(hours=23)
    cc = [x for x in out if x.startswith("collisions")]
    out[cc] = out[cc].fillna(0)
    out.loc[out.index > last, cc] = np.nan
    out["snow311_total"] = s.groupby("hour").size()
    for cat, n in s.groupby(["hour", "category"], observed=True).size().unstack(fill_value=0).items():
        out[f"snow311_{cat}"] = n
    sc = [x for x in out if x.startswith("snow311")]
    out[sc] = out[sc].fillna(0)
    out.loc[out.index > s["hour"].max(), sc] = np.nan
    missing_years = set(range(idx[0].year, idx[-1].year + 1)) - set(s["hour"].dt.year.unique())
    out.loc[out.index.year.isin(list(missing_years)), sc] = np.nan  # a year whose file failed to load
    out["snow311_road_24h"] = (out.get("snow311_road_plow", 0) + out.get("snow311_road_salt", 0)).rolling(
        24, min_periods=1).sum()
    return out.reset_index().astype({c: "float32" for c in cc + sc + ["snow311_road_24h"]})
