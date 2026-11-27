"""
poster_cache.py — Fetches and caches TMDB poster URLs for movies.
Uses TMDB public API (free, no auth required for images).
Poster images are served from: https://image.tmdb.org/t/p/w342/{poster_path}
"""

import os
import csv
import json
import urllib.request
import urllib.error
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LINKS_CSV = os.path.join(BASE_DIR, "data", "links.csv")
CACHE_FILE = os.path.join(BASE_DIR, "data", "poster_cache.json")

# TMDB public API key (v3 read-only, shared demo key)
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"
TMDB_BASE = "https://api.themoviedb.org/3/movie/{tmdb_id}?api_key={key}&language=en-US"
TMDB_IMG = "https://image.tmdb.org/t/p/w342{path}"


def load_links():
    """Returns dict: movie_id -> tmdb_id"""
    links = {}
    if not os.path.exists(LINKS_CSV):
        return links
    with open(LINKS_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mid = int(row["movieId"])
                tmdb = row.get("tmdbId", "").strip()
                if tmdb and tmdb != "":
                    links[mid] = int(tmdb)
            except (ValueError, KeyError):
                pass
    return links


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def fetch_poster_path(tmdb_id: int, retries=2) -> str:
    """Fetch poster_path from TMDB API. Returns '' on failure."""
    url = TMDB_BASE.format(tmdb_id=tmdb_id, key=TMDB_API_KEY)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("poster_path", "") or ""
        except Exception:
            time.sleep(0.3)
    return ""


def build_poster_cache(movie_ids: list, progress_callback=None) -> dict:
    """
    Fetches poster URLs for given movie_ids.
    Returns dict: movie_id (str) -> poster_url
    """
    links = load_links()
    cache = load_cache()

    # Find uncached movies that have TMDB IDs
    uncached = [mid for mid in movie_ids if str(mid) not in cache and mid in links]

    total = len(uncached)
    for i, mid in enumerate(uncached):
        tmdb_id = links[mid]
        path = fetch_poster_path(tmdb_id)
        cache[str(mid)] = TMDB_IMG.format(path=path) if path else ""
        if progress_callback:
            progress_callback(i + 1, total)
        time.sleep(0.05)  # be polite to TMDB

    save_cache(cache)
    return cache


def get_poster_url(movie_id: int, cache: dict) -> str:
    return cache.get(str(movie_id), "")
