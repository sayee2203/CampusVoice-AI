"""Upload validation, column mapping and data-quality checks (CSV / Excel)."""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd

ALLOWED_EXT = {".csv", ".xlsx"}
MAX_MB = 25


class DataError(ValueError):
    """User-facing data problem (bad file, missing column...)."""


def read_upload(data: bytes, filename: str, sheet=None, max_mb: int = MAX_MB) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise DataError(f"Unsupported file type '{ext or filename}'. Upload a .csv or .xlsx file.")
    if not data:
        raise DataError("The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise DataError(f"File is larger than {max_mb} MB. Split it or remove unused columns.")
    try:
        if ext == ".csv":
            df, last = None, None
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
                    break
                except UnicodeDecodeError as e:
                    last = e
            if df is None:
                raise DataError(f"Could not decode the CSV file ({last}). Save it as UTF-8.")
        else:
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0, engine="openpyxl")
    except DataError:
        raise
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, KeyError, OSError) as e:
        raise DataError(f"Could not read the file: {e}") from e
    if df.empty or df.shape[1] == 0:
        raise DataError("The file has no rows or no columns.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def excel_sheets(data: bytes) -> list[str]:
    try:
        return pd.ExcelFile(io.BytesIO(data), engine="openpyxl").sheet_names
    except Exception:
        return []


def load_path(path) -> pd.DataFrame:
    p = Path(path)
    return read_upload(p.read_bytes(), p.name)


def parse_dates(series: pd.Series) -> pd.Series:
    def conv(**kw):
        try:
            return pd.to_datetime(series, errors="coerce", format="mixed", **kw)
        except (TypeError, ValueError):
            return pd.to_datetime(series, errors="coerce", **kw)
    a, b = conv(), conv(dayfirst=True)
    return b if b.notna().sum() > a.notna().sum() else a


def suggest_mapping(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    low = {c: c.lower() for c in cols}
    text = None
    for key in ("feedback", "comment", "review", "response", "remark", "opinion", "text"):
        text = next((c for c in cols if key in low[c]), None)
        if text:
            break
    if text is None:
        obj = [c for c in cols if df[c].dtype == object]
        if obj:
            text = max(obj, key=lambda c: df[c].dropna().astype(str).str.len().mean())
    date = next((c for c in cols if any(k in low[c] for k in ("date", "timestamp", "time", "created"))), None)
    if date is None:
        for c in cols:
            if c != text and df[c].dtype == object and parse_dates(df[c].head(50)).notna().mean() >= 0.8:
                date = c
                break
    lang = next((c for c in cols if "lang" in low[c]), None)
    return {"text": text, "date": date, "language": lang}


def prepare(df: pd.DataFrame, mapping: dict, drop_duplicates: bool = False):
    """Return (clean_df, report). Never mutates the input."""
    text = mapping.get("text")
    if not text or text not in df.columns:
        raise DataError("No feedback text column selected. Choose the column that contains the comments.")
    out = df.copy()
    out["source_row"] = range(2, len(out) + 2)  # spreadsheet-style row numbers
    for std in ("feedback", "date", "language_given"):  # avoid clashes with unrelated columns
        if std in out.columns and mapping.get({"feedback": "text", "date": "date", "language_given": "language"}[std]) != std:
            out = out.rename(columns={std: f"{std}_original"})
    rename = {text: "feedback"}
    if mapping.get("date") in out.columns:
        rename[mapping["date"]] = "date"
    if mapping.get("language") in out.columns:
        rename[mapping["language"]] = "language_given"
    out = out.rename(columns=rename)
    out["feedback"] = out["feedback"].fillna("").astype(str).str.strip()
    out["date"] = parse_dates(out["date"]) if "date" in out.columns else pd.NaT
    if "language_given" not in out.columns:
        out["language_given"] = None
    rows_in = len(out)
    empty = out["feedback"].eq("") | out["feedback"].str.lower().isin(["nan", "none", "null"])
    out = out[~empty].copy()
    key = out["feedback"].str.lower().str.replace(r"\s+", " ", regex=True)
    dup = key.duplicated(keep="first")
    n_dup = int(dup.sum())
    if drop_duplicates:
        out = out[~dup].copy()
    out = out.reset_index(drop=True)
    out.insert(0, "comment_id", range(1, len(out) + 1))
    report = {
        "rows_in": rows_in, "rows_out": len(out), "empty_removed": int(empty.sum()),
        "duplicates_found": n_dup, "duplicates_removed": n_dup if drop_duplicates else 0,
        "very_short": int((out["feedback"].str.len() < 4).sum()),
        "has_dates": bool(out["date"].notna().any()), "missing_dates": int(out["date"].isna().sum()),
        "missing_by_column": {c: int(v) for c, v in df.isna().sum().items() if v},
    }
    return out, report


def save_copy(df: pd.DataFrame, folder="saved_datasets", stem="feedback") -> Path:
    """Save a NEW timestamped copy; never overwrites an existing file."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p
