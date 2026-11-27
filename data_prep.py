"""
data_prep.py - Converts raw MovieLens data to the format expected by the recommender.
Samples a manageable subset (top popular movies + their ratings) for fast startup.
"""

import csv
import os
import random
from collections import defaultdict

RAW_MOVIES = os.path.join(os.path.dirname(__file__), "data", "movies.csv")
RAW_RATINGS = os.path.join(os.path.dirname(__file__), "data", "ratings.csv")
OUT_MOVIES = os.path.join(os.path.dirname(__file__), "data", "movies_clean.csv")
OUT_RATINGS = os.path.join(os.path.dirname(__file__), "data", "ratings_clean.csv")

# How many movies and ratings to keep
MAX_MOVIES = 2000       # top 2000 most-rated movies
MAX_RATINGS = 50000     # up to 50,000 ratings from those movies
MAX_USERS = 500         # keep at most 500 distinct users

# Genre → description template (since raw data has no descriptions)
GENRE_DESCRIPTIONS = {
    "Action": "A high-octane adventure filled with intense action sequences, explosive stunts, and gripping confrontations.",
    "Adventure": "An exciting journey into the unknown, following heroes on epic quests across exotic lands.",
    "Animation": "A beautifully animated film bringing colorful characters and imaginative worlds to life.",
    "Children": "A heartwarming and fun story designed for young audiences and families to enjoy together.",
    "Comedy": "A hilarious and light-hearted film guaranteed to leave you laughing out loud.",
    "Crime": "A gripping crime story exploring the dark underworld of criminal masterminds and law enforcement.",
    "Documentary": "An eye-opening documentary that reveals fascinating truths about our world.",
    "Drama": "A powerful and emotionally resonant drama exploring deep human relationships and personal struggles.",
    "Fantasy": "A magical fantasy epic filled with mythical creatures, enchanted worlds, and legendary heroes.",
    "Film-Noir": "A stylish and atmospheric noir thriller with morally ambiguous characters and shadowy intrigue.",
    "Horror": "A terrifying horror film filled with suspense, scares, and spine-chilling moments.",
    "Musical": "A spectacular musical with memorable songs and show-stopping dance numbers.",
    "Mystery": "A suspenseful mystery that keeps you guessing until the very last moment.",
    "Romance": "A captivating love story that explores the joy, heartbreak, and beauty of romance.",
    "Sci-Fi": "A mind-bending science fiction film exploring futuristic technology, space travel, and humanity's fate.",
    "Thriller": "A tense and gripping thriller that keeps you on the edge of your seat.",
    "War": "A powerful and moving war story depicting the heroism and tragedy of armed conflict.",
    "Western": "A classic tale of the American frontier with cowboys, outlaws, and rugged landscapes.",
    "IMAX": "A visually stunning cinematic experience designed for the grandest screens.",
}

def get_description(genres):
    """Generate a description based on the first recognized genre."""
    for g in genres:
        if g in GENRE_DESCRIPTIONS:
            return GENRE_DESCRIPTIONS[g]
    return "An engaging film that captivates audiences with its compelling story and memorable characters."


def parse_year(title):
    """Extract year from MovieLens title format: 'Title (YEAR)'"""
    if title.endswith(")") and len(title) > 6:
        year_str = title[-5:-1]
        if year_str.isdigit():
            return int(year_str), title[:-7].strip()
    return 0, title


def run():
    if os.path.exists(OUT_MOVIES) and os.path.exists(OUT_RATINGS):
        print("✓ Clean data files already exist — skipping prep.")
        return

    print("⏳ Preparing dataset (one-time setup)...")

    # Step 1: Read all movies
    all_movies = {}  # movieId -> {title, year, genres}
    with open(RAW_MOVIES, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = int(row["movieId"])
            genres_raw = row["genres"].split("|")
            genres = [g for g in genres_raw if g != "(no genres listed)"]
            if not genres:
                genres = ["Drama"]
            year, clean_title = parse_year(row["title"])
            all_movies[mid] = {
                "title": clean_title,
                "year": year if year else 2000,
                "genres": genres,
            }

    # Step 2: Stream ratings — count per movie to find popular ones
    print("  Counting movie popularity from ratings...")
    movie_rating_count = defaultdict(int)
    movie_rating_sum = defaultdict(float)

    # We stream the big file just for counts first
    sample_rows = []
    sample_limit = 500000  # read first 500k lines to estimate popularity
    with open(RAW_RATINGS, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= sample_limit:
                break
            mid = int(row["movieId"])
            rating = float(row["rating"])
            movie_rating_count[mid] += 1
            movie_rating_sum[mid] += rating
            sample_rows.append(row)

    # Step 3: Pick top MAX_MOVIES most-rated movies that exist in our movie dict
    top_movie_ids = sorted(
        [m for m in movie_rating_count if m in all_movies],
        key=lambda m: movie_rating_count[m],
        reverse=True
    )[:MAX_MOVIES]
    top_movie_set = set(top_movie_ids)

    # Step 4: Filter ratings to those movies, then sample users
    relevant_rows = [r for r in sample_rows if int(r["movieId"]) in top_movie_set]
    
    # Remap user IDs to small consecutive integers (1..N)
    user_id_map = {}
    next_uid = 1
    for row in relevant_rows:
        raw_uid = row["userId"]
        if raw_uid not in user_id_map:
            if next_uid > MAX_USERS:
                break
            user_id_map[raw_uid] = next_uid
            next_uid += 1

    final_ratings = [
        r for r in relevant_rows
        if r["userId"] in user_id_map
    ]
    # Sample down to MAX_RATINGS
    if len(final_ratings) > MAX_RATINGS:
        random.seed(42)
        final_ratings = random.sample(final_ratings, MAX_RATINGS)

    # Step 5: Keep only movies that actually have ratings
    rated_movie_ids = {int(r["movieId"]) for r in final_ratings}

    # Step 6: Write clean movies CSV
    with open(OUT_MOVIES, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["movie_id", "title", "genres", "year", "description"])
        for mid in sorted(rated_movie_ids):
            m = all_movies[mid]
            genre_str = "|".join(m["genres"])
            desc = get_description(m["genres"])
            writer.writerow([mid, m["title"], genre_str, m["year"], desc])

    # Step 7: Write clean ratings CSV
    with open(OUT_RATINGS, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "movie_id", "rating", "timestamp"])
        for row in final_ratings:
            if row["userId"] in user_id_map:
                writer.writerow([
                    user_id_map[row["userId"]],
                    row["movieId"],
                    row["rating"],
                    row.get("timestamp", 0)
                ])

    n_movies = len(rated_movie_ids)
    n_ratings = len(final_ratings)
    n_users = len(user_id_map)
    print(f"✓ Done! Saved {n_movies} movies, {n_ratings} ratings, {n_users} users.")
    print(f"  → {OUT_MOVIES}")
    print(f"  → {OUT_RATINGS}")


if __name__ == "__main__":
    run()
