"""
Data models and dataset loading utilities for the Movie Recommendation System.
Designed to be dependency-free (pure standard library) while optionally leveraging NumPy/Pandas if present.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import csv
import math
import os


@dataclass
class Movie:
    movie_id: int
    title: str
    genres: List[str]
    year: int
    description: str

    @property
    def genre_string(self) -> str:
        return " | ".join(self.genres)

    def __repr__(self) -> str:
        return f"Movie(id={self.movie_id}, title='{self.title}', year={self.year}, genres={self.genres})"


@dataclass
class Rating:
    user_id: int
    movie_id: int
    rating: float
    timestamp: int


@dataclass
class RecommendationResult:
    movie: Movie
    score: float
    stage: str
    explanation: str

    def __repr__(self) -> str:
        return (f"[{self.stage}] {self.movie.title} ({self.movie.year}) "
                f"- Score: {self.score:.2f} | Reason: {self.explanation}")


class Dataset:
    """Manages loading and indexing movie and rating data."""

    def __init__(self, movies_path: str, ratings_path: str):
        self.movies_path = movies_path
        self.ratings_path = ratings_path

        self.movies: Dict[int, Movie] = {}
        self.title_to_id: Dict[str, int] = {}
        self.ratings: List[Rating] = []

        # Indexes for fast lookup
        self.user_ratings: Dict[int, Dict[int, float]] = {}  # user_id -> {movie_id: rating}
        self.movie_ratings: Dict[int, Dict[int, float]] = {}  # movie_id -> {user_id: rating}

        self.load()

    def load(self):
        # 1. Load movies
        if not os.path.exists(self.movies_path):
            raise FileNotFoundError(f"Movies file not found: {self.movies_path}")

        with open(self.movies_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                m_id = int(row["movie_id"])
                title = row["title"].strip()
                genres = [g.strip() for g in row["genres"].split("|") if g.strip()]
                year = int(row["year"]) if row.get("year") else 0
                description = row.get("description", "").strip()

                movie = Movie(
                    movie_id=m_id,
                    title=title,
                    genres=genres,
                    year=year,
                    description=description
                )
                self.movies[m_id] = movie
                self.title_to_id[title.lower()] = m_id

        # 2. Load ratings
        if not os.path.exists(self.ratings_path):
            raise FileNotFoundError(f"Ratings file not found: {self.ratings_path}")

        with open(self.ratings_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                u_id = int(row["user_id"])
                m_id = int(row["movie_id"])
                score = float(row["rating"])
                ts = int(row.get("timestamp", 0))

                rating = Rating(user_id=u_id, movie_id=m_id, rating=score, timestamp=ts)
                self.ratings.append(rating)

                if u_id not in self.user_ratings:
                    self.user_ratings[u_id] = {}
                self.user_ratings[u_id][m_id] = score

                if m_id not in self.movie_ratings:
                    self.movie_ratings[m_id] = {}
                self.movie_ratings[m_id][u_id] = score

    def get_movie_by_id(self, movie_id: int) -> Optional[Movie]:
        return self.movies.get(movie_id)

    def find_movie_by_title(self, query: str) -> Optional[Movie]:
        q = query.strip().lower()
        if q in self.title_to_id:
            return self.movies[self.title_to_id[q]]
        # Partial match
        for title, m_id in self.title_to_id.items():
            if q in title:
                return self.movies[m_id]
        return None

    def get_all_genres(self) -> List[str]:
        genre_set = set()
        for m in self.movies.values():
            genre_set.update(m.genres)
        return sorted(list(genre_set))

    def get_user_rated_movies(self, user_id: int) -> Dict[int, float]:
        return self.user_ratings.get(user_id, {})

    def get_average_rating(self, movie_id: int) -> float:
        ratings = self.movie_ratings.get(movie_id, {})
        if not ratings:
            return 3.0  # Default prior
        return sum(ratings.values()) / len(ratings)

    def get_global_mean_rating(self) -> float:
        if not self.ratings:
            return 3.0
        return sum(r.rating for r in self.ratings) / len(self.ratings)
