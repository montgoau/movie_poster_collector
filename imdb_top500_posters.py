#!/usr/bin/env python3
"""
IMDb Top Poster Downloader (overall + per-genre, multi-poster, CSV log, dedup aware)

• Builds an overall Top-N list of feature films from IMDb public datasets using an IMDb-style weighted rating.
• Optionally builds per-genre Top-N lists (e.g., Top 100 Action, Top 100 Drama, …).
• Downloads poster images from TMDb.
• Filters by minimum resolution (default ≥ 2000x3000) and English language only (default).
• Saves all eligible posters per title when --all-eligible is set (ignores --max-per-movie).
• Writes a CSV log of all saves/skips with reasons and list names.
• Deduplication: download posters once per movie; later lists log status=DUPLICATE pointing to original path.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from tqdm import tqdm

# ---------------- Constants ----------------
IMDB_BASE = "https://datasets.imdbws.com/"
IMDB_BASICS = "title.basics.tsv.gz"
IMDB_RATINGS = "title.ratings.tsv.gz"

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_FIND_ENDPOINT = "/find/{imdb_id}"
TMDB_IMAGES_ENDPOINT = "/movie/{tmdb_id}/images"

HEADERS = {"User-Agent": "IMDbTopPosterDownloader/2.3"}

# ---------------- Helpers ----------------
def die(msg: str, code: int = 1) -> None:
    print(f"[error] {msg}", file=sys.stderr)
    sys.exit(code)

def safe_filename(name: str, max_len: int = 150) -> str:
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name[:max_len]

@dataclass
class Poster:
    file_path: str
    width: int
    height: int
    language: Optional[str]
    vote_average: float
    vote_count: int

# ---------------- IMDb dataset ----------------
def download(url: str, dest: Path, chunk: int = 1 << 16) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for part in r.iter_content(chunk_size=chunk):
                if part:
                    f.write(part)

def load_imdb(cache_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    basics_path, ratings_path = cache_dir / IMDB_BASICS, cache_dir / IMDB_RATINGS
    if not basics_path.exists():
        print("Downloading IMDb basics…")
        download(IMDB_BASE + IMDB_BASICS, basics_path)
    if not ratings_path.exists():
        print("Downloading IMDb ratings…")
        download(IMDB_BASE + IMDB_RATINGS, ratings_path)

    basics = pd.read_csv(
        basics_path,
        sep="\t",
        compression="gzip",
        usecols=["tconst", "primaryTitle", "startYear", "titleType", "isAdult", "genres"],
        dtype={"tconst": "string", "primaryTitle": "string", "startYear": "string",
               "titleType": "string", "isAdult": "Int8", "genres": "string"},
        na_values="\\N",
        keep_default_na=True,
    )
    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        compression="gzip",
        usecols=["tconst", "averageRating", "numVotes"],
        dtype={"tconst": "string", "averageRating": "float32", "numVotes": "int32"},
        na_values="\\N",
        keep_default_na=True,
    )
    return basics, ratings

def _compute_weighted(df: pd.DataFrame, min_votes: int) -> pd.DataFrame:
    C = df["averageRating"].mean()
    m = float(min_votes)
    v = df["numVotes"].astype("float32")
    R = df["averageRating"].astype("float32")
    df = df.copy()
    df["weightedRating"] = (v / (v + m)) * R + (m / (v + m)) * C
    return df

def compute_top_overall(basics: pd.DataFrame, ratings: pd.DataFrame,
                        limit: int = 500, min_votes: int = 25_000) -> pd.DataFrame:
    df = basics.merge(ratings, on="tconst", how="inner")
    df = df[(df["titleType"] == "movie") & (df["isAdult"] == 0)].copy()
    df = df[df["startYear"].notna()].copy()
    df["year"] = pd.to_numeric(df["startYear"], errors="coerce").astype("Int32")
    df = df[df["numVotes"] >= min_votes].copy()
    df = _compute_weighted(df, min_votes)
    df.sort_values(["weightedRating", "numVotes", "averageRating"],
                   ascending=[False, False, False], inplace=True)
    df = df.head(limit).reset_index(drop=True)
    df["rank"] = df.index + 1
    df["list_name"] = "overall"
    return df

def compute_top_by_genre(basics: pd.DataFrame, ratings: pd.DataFrame,
                         genres: List[str], per_genre_limit: int, min_votes: int) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    base = basics.merge(ratings, on="tconst", how="inner")
    base = base[(base["titleType"] == "movie") & (base["isAdult"] == 0)].copy()
    base = base[base["startYear"].notna()].copy()
    base["year"] = pd.to_numeric(base["startYear"], errors="coerce").astype("Int32")
    base = base[base["numVotes"] >= min_votes].copy()
    base["genres"] = base["genres"].fillna("").astype(str)

    for g in genres:
        g_clean = g.strip()
        if not g_clean:
            continue
        g_token = re.sub(r"\s+", "-", g_clean)  # normalize "film noir" -> "film-noir"
        pattern = fr"(?:^|,){re.escape(g_token)}(?:,|$)"
        mask = base["genres"].str.contains(pattern, case=False, regex=True)

        df = base[mask].copy()
        if df.empty:
            out[g_clean] = df
            continue
        df = _compute_weighted(df, min_votes)
        df.sort_values(["weightedRating", "numVotes", "averageRating"],
                       ascending=[False, False, False], inplace=True)
        df = df.head(per_genre_limit).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["list_name"] = f"genre:{g_clean}"
        out[g_clean] = df
    return out

# ---------------- TMDb ----------------
class TMDbClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("TMDB_API_KEY")
        if not self.api_key:
            die("TMDB_API_KEY is not set. Export it or pass --tmdb-key.")
        self.s = requests.Session()
        self.s.headers.update(HEADERS)

    def _get(self, path: str, params: Dict) -> dict:
        params = {k: v for k, v in params.items() if v is not None}
        params["api_key"] = self.api_key
        r = self.s.get(TMDB_API_BASE + path, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(2)
            r = self.s.get(TMDB_API_BASE + path, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def find_tmdb_id(self, imdb_id: str) -> Optional[int]:
        d = self._get(TMDB_FIND_ENDPOINT.format(imdb_id=imdb_id), {"external_source": "imdb_id"})
        m = d.get("movie_results") or []
        return int(m[0]["id"]) if m else None

    def get_posters(self, tmdb_id: int, include_langs: str = "en") -> List[Poster]:
        # include_langs='en' ensures TMDb only returns English posters
        d = self._get(TMDB_IMAGES_ENDPOINT.format(tmdb_id=tmdb_id), {"include_image_language": include_langs})
        posters: List[Poster] = []
        for p in (d.get("posters") or []):
            posters.append(Poster(
                file_path=p.get("file_path"),
                width=int(p.get("width", 0) or 0),
                height=int(p.get("height", 0) or 0),
                language=p.get("iso_639_1"),
                vote_average=float(p.get("vote_average", 0.0) or 0.0),
                vote_count=int(p.get("vote_count", 0) or 0),
            ))
        return posters

    def build_url(self, file_path: str) -> str:
        return f"https://image.tmdb.org/t/p/original{file_path}"

# ---------------- Download ----------------
def download_image(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
        if r.status_code == 404:
            return False
        r.raise_for_status()
        with open(dest, "wb") as f:
            for ch in r.iter_content(1 << 16):
                if ch:
                    f.write(ch)
    return True

# ---------------- Processing ----------------
def process_list(
    list_df: pd.DataFrame,
    list_name: str,
    out_dir: Path,
    tmdb: TMDbClient,
    min_width: int,
    min_height: int,
    english_only: bool,
    theatrical_only: bool,  # kept for compatibility; ignored when english_only=True
    max_per_movie: int,
    all_eligible: bool,
    writer: csv.writer,
    seen_paths: Dict[str, str],
) -> None:
    # per-genre subfolders for neatness
    if list_name.startswith("genre:"):
        genre = list_name.split(":", 1)[1]
        out_dir = out_dir / "genre" / safe_filename(genre)
    out_dir.mkdir(parents=True, exist_ok=True)

    include_langs = "en" if english_only else "en,null"

    for rank, row in enumerate(
        tqdm(list_df.itertuples(index=False), total=len(list_df), desc=f"{list_name} posters"),
        start=1,
    ):
        imdb_id = row.tconst
        title = str(row.primaryTitle)
        year = int(row.year) if pd.notna(row.year) else None

        # Dedup across lists
        if imdb_id in seen_paths:
            writer.writerow([list_name, rank, imdb_id, "", title, year, row.averageRating, row.numVotes,
                             "", "", "", "", "", "", seen_paths[imdb_id], "", "DUPLICATE"])
            continue

        tmdb_id = tmdb.find_tmdb_id(imdb_id)
        if not tmdb_id:
            writer.writerow([list_name, rank, imdb_id, "", title, year, row.averageRating, row.numVotes,
                             "", "", "", "", "", "", "", "", "NO_TMDB_ID"])
            continue

        posters = tmdb.get_posters(tmdb_id, include_langs=include_langs)
        if not posters:
            writer.writerow([list_name, rank, imdb_id, tmdb_id, title, year, row.averageRating, row.numVotes,
                             "", "", "", "", "", "", "", "", "NO_POSTERS"])
            continue

        # Strict English-only filter
        if english_only:
            posters = [p for p in posters if p.language == "en"]

        # (Optional) legacy heuristic: keep likely theatrical one-sheets
        if (not english_only) and theatrical_only:
            posters = [p for p in posters if p.language in ("en", None)]

        # Resolution filter: width >= min_width AND height >= min_height
        posters = [p for p in posters if (p.width >= min_width and p.height >= min_height)]
        if not posters:
            writer.writerow([list_name, rank, imdb_id, tmdb_id, title, year, row.averageRating, row.numVotes,
                             "", "", "", "", "", "", "", "", "NO_POSTER_MEETS_SIZE_OR_LANG"])
            continue

        # Sort for stable naming (still save all if --all-eligible)
        posters.sort(key=lambda p: (p.vote_average, p.vote_count, p.width * p.height), reverse=True)

        saved = 0
        for i, p in enumerate(posters, start=1):
            if (not all_eligible) and (saved >= max_per_movie):
                break
            url = tmdb.build_url(p.file_path)
            suffix = f"-{i:02d}" if (all_eligible or max_per_movie > 1) else ""
            fname = f"{rank:03d}-{safe_filename(title)}({year})-{imdb_id}{suffix}.jpg"
            dest = out_dir / fname
            ok = download_image(url, dest)
            status = "OK" if ok else "DL_FAIL"
            if ok:
                saved += 1
                if imdb_id not in seen_paths:
                    seen_paths[imdb_id] = str(dest)
            writer.writerow([list_name, rank, imdb_id, tmdb_id, title, year, row.averageRating, row.numVotes,
                             i, p.width, p.height, p.language, f"{p.vote_average:.2f}", p.vote_count,
                             str(dest if ok else ""), url, status])

        if saved == 0:
            writer.writerow([list_name, rank, imdb_id, tmdb_id, title, year, row.averageRating, row.numVotes,
                             "", "", "", "", "", "", "", "", "NO_SAVED_AFTER_FILTERS"])

# ---------------- Run ----------------
def run(
    out_dir: Path,
    limit: int,
    min_votes: int,
    min_width: int,
    min_height: int,
    english_only: bool,
    tmdb_key: Optional[str],
    cache_dir: Path,
    max_per_movie: int,
    theatrical_only: bool,
    all_eligible: bool,
    log_csv: Path,
    genres: List[str],
    per_genre_limit: int,
    skip_overall: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    basics, ratings = load_imdb(cache_dir)
    tmdb = TMDbClient(tmdb_key)
    seen_paths: Dict[str, str] = {}

    with open(log_csv, "w", newline="", encoding="utf-8") as logf:
        writer = csv.writer(logf)
        writer.writerow([
            "list", "rank_in_list", "imdb_id", "tmdb_id", "title", "year", "avgRating", "numVotes",
            "poster_idx", "poster_w", "poster_h", "poster_lang", "poster_vote_avg", "poster_vote_cnt",
            "saved_path", "poster_url", "status"
        ])

        if not skip_overall:
            overall = compute_top_overall(basics, ratings, limit=limit, min_votes=min_votes)
            process_list(overall, "overall", out_dir, tmdb,
                         min_width, min_height, english_only, theatrical_only,
                         max_per_movie, all_eligible, writer, seen_paths)

        if genres:
            by_genre = compute_top_by_genre(basics, ratings, genres, per_genre_limit, min_votes)
            for g, df in by_genre.items():
                name = f"genre:{g}"
                process_list(df, name, out_dir, tmdb,
                             min_width, min_height, english_only, theatrical_only,
                             max_per_movie, all_eligible, writer, seen_paths)

# ---------------- CLI ----------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download highest-res English posters for IMDb top-rated movies via TMDb (overall + per-genre, dedup aware)"
    )
    p.add_argument("--out", type=Path, default=Path("posters"), help="Output directory for posters")
    p.add_argument("--limit", type=int, default=500, help="Overall Top-N to process")
    p.add_argument("--min-votes", type=int, default=25000, help="Minimum votes for inclusion")

    # New: explicit resolution gate (defaults to 2000x3000)
    p.add_argument("--min-width", type=int, default=2000, help="Minimum poster width in pixels")
    p.add_argument("--min-height", type=int, default=3000, help="Minimum poster height in pixels")

    # New: English-only by default
    p.add_argument("--english-only", action="store_true", help="Restrict to English posters only (iso_639_1 == 'en')")
    p.set_defaults(english_only=True)  # default on

    p.add_argument("--tmdb-key", default=os.getenv("TMDB_API_KEY"), help="TMDb API key (or set TMDB_API_KEY env var)")
    p.add_argument("--cache", type=Path, default=Path(".imdb_cache"), help="IMDb datasets cache folder")

    # Legacy knobs (kept for compatibility)
    p.add_argument("--max-per-movie", type=int, default=1, help="Cap posters per title AFTER filters (ignored with --all-eligible)")
    p.add_argument("--theatrical-only", action="store_true", help="Legacy heuristic: English/neutral + highest-voted (ignored when --english-only)")

    # New: download every poster that passes filters
    p.add_argument("--all-eligible", action="store_true", help="Download all posters that meet filters (ignores --max-per-movie)")

    p.add_argument("--log", type=Path, default=Path("download_log.csv"), help="CSV log path")
    p.add_argument("--genres", type=str, default="", help="Comma-separated genres for per-genre lists (e.g., 'Action,Drama,Sci-Fi')")
    p.add_argument("--per-genre-limit", type=int, default=100, help="Number of top movies per genre")
    p.add_argument("--skip-overall", action="store_true", help="Only process per-genre lists; skip overall Top-N")
    return p.parse_args(argv)

if __name__ == "__main__":
    args = parse_args()
    genres = [g.strip() for g in args.genres.split(",") if g.strip()] if args.genres else []
    run(
        out_dir=args.out,
        limit=args.limit,
        min_votes=args.min_votes,
        min_width=args.min_width,
        min_height=args.min_height,
        english_only=args.english_only,
        tmdb_key=args.tmdb_key,
        cache_dir=args.cache,
        max_per_movie=args.max_per_movie,
        theatrical_only=args.theatrical_only,
        all_eligible=args.all_eligible,
        log_csv=args.log,
        genres=genres,
        per_genre_limit=args.per_genre_limit,
        skip_overall=args.skip_overall,
    )
