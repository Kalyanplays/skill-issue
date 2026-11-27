"""
Content-Based Recommendation Engine.
Computes similarity between movies based on genres, keywords, and description
using TF-IDF feature weighting and Cosine Similarity.
"""

from typing import List, Dict, Tuple, Optional
import math
import re
from .models import Dataset, Movie, RecommendationResult

# Common English stop words for description processing
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with",
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours"
}


class ContentBasedRecommender:
    """
    Builds content vectors from genres and description text, then recommends
    items using Cosine Similarity.
    """

    def __init__(self, dataset: Dataset, genre_boost: float = 3.0):
        self.dataset = dataset
        self.genre_boost = genre_boost  # Extra weighting for genres vs synopsis words
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.movie_vectors: Dict[int, Dict[int, float]] = {}  # movie_id -> {word_idx: tf_idf}
        self.movie_norms: Dict[int, float] = {}  # L2 norm for each movie vector

        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return [w for w in words if len(w) > 2 and w not in STOP_WORDS]

    def _build_index(self):
        doc_count = len(self.dataset.movies)
        if doc_count == 0:
            return

        doc_frequencies: Dict[str, int] = {}
        tokenized_docs: Dict[int, List[str]] = {}

        # 1. Collect tokens with genre boosting
        for m_id, movie in self.dataset.movies.items():
            tokens = []
            # Repeat genre tokens to boost importance
            for genre in movie.genres:
                g_token = f"genre_{genre.lower()}"
                tokens.extend([g_token] * int(self.genre_boost))

            # Description tokens
            desc_tokens = self._tokenize(movie.description)
            tokens.extend(desc_tokens)
            tokenized_docs[m_id] = tokens

            # Document frequency
            unique_tokens = set(tokens)
            for t in unique_tokens:
                doc_frequencies[t] = doc_frequencies.get(t, 0) + 1

        # 2. Build vocabulary and IDF
        for idx, (term, df) in enumerate(doc_frequencies.items()):
            self.vocabulary[term] = idx
            # Standard smoothed IDF formula: log((N + 1) / (df + 1)) + 1
            self.idf[term] = math.log((doc_count + 1.0) / (df + 1.0)) + 1.0

        # 3. Compute TF-IDF vectors and norms for each movie
        for m_id, tokens in tokenized_docs.items():
            if not tokens:
                continue
            # Term Frequency (TF)
            tf_counts: Dict[str, int] = {}
            for t in tokens:
                tf_counts[t] = tf_counts.get(t, 0) + 1

            total_tokens = len(tokens)
            vec: Dict[int, float] = {}
            sum_sq = 0.0

            for t, count in tf_counts.items():
                tf = count / total_tokens
                tfidf = tf * self.idf[t]
                term_idx = self.vocabulary[t]
                vec[term_idx] = tfidf
                sum_sq += tfidf * tfidf

            norm = math.sqrt(sum_sq)
            self.movie_vectors[m_id] = vec
            self.movie_norms[m_id] = norm if norm > 0 else 1.0

    def compute_similarity(self, m_id1: int, m_id2: int) -> float:
        """Computes Cosine Similarity between two movies."""
        v1 = self.movie_vectors.get(m_id1, {})
        v2 = self.movie_vectors.get(m_id2, {})
        norm1 = self.movie_norms.get(m_id1, 1.0)
        norm2 = self.movie_norms.get(m_id2, 1.0)

        if not v1 or not v2:
            return 0.0

        # Compute dot product over intersecting indices (sparse)
        dot = 0.0
        # Iterate over smaller dict
        if len(v1) > len(v2):
            v1, v2 = v2, v1
        for idx, val1 in v1.items():
            if idx in v2:
                dot += val1 * v2[idx]

        return dot / (norm1 * norm2)

    def recommend_similar_movies(self, movie_id: int, top_n: int = 5) -> List[RecommendationResult]:
        """
        'More Like This' / 'Because You Watched' recommendations.
        Returns top_n most similar movies to movie_id.
        """
        target = self.dataset.get_movie_by_id(movie_id)
        if not target:
            return []

        scores: List[Tuple[int, float]] = []
        for other_id in self.dataset.movies:
            if other_id == movie_id:
                continue
            sim = self.compute_similarity(movie_id, other_id)
            scores.append((other_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for other_id, score in scores[:top_n]:
            other_movie = self.dataset.movies[other_id]
            # Find shared genres for human-readable explanation
            common_genres = set(target.genres).intersection(set(other_movie.genres))
            genre_str = ", ".join(common_genres) if common_genres else "thematic elements"
            results.append(
                RecommendationResult(
                    movie=other_movie,
                    score=round(score, 4),
                    stage="Content-Based (Item-Item)",
                    explanation=f"Shares genres ({genre_str}) & plot themes with '{target.title}'"
                )
            )
        return results

    def recommend_for_user_profile(self, user_id: int, top_n: int = 5,
                                   exclude_rated: bool = True) -> List[RecommendationResult]:
        """
        Builds a user taste profile vector from movies the user rated positively
        (rating >= 3.5), then computes similarity across all unrated movies.
        """
        user_ratings = self.dataset.get_user_rated_movies(user_id)
        if not user_ratings:
            return []

        # 1. Aggregate user vector
        profile_vec: Dict[int, float] = {}
        total_weight = 0.0

        for m_id, rating in user_ratings.items():
            if rating < 3.0:
                continue  # Skip movies user disliked
            weight = rating - 2.5  # Give higher weight to 4.5 and 5.0
            total_weight += weight
            m_vec = self.movie_vectors.get(m_id, {})
            for idx, val in m_vec.items():
                profile_vec[idx] = profile_vec.get(idx, 0.0) + val * weight

        if not profile_vec or total_weight == 0:
            return []

        # Normalize profile vector
        sum_sq = sum(v * v for v in profile_vec.values())
        profile_norm = math.sqrt(sum_sq) if sum_sq > 0 else 1.0

        # 2. Score unrated movies against user profile
        scored: List[Tuple[int, float]] = []
        for m_id, m_vec in self.movie_vectors.items():
            if exclude_rated and m_id in user_ratings:
                continue

            dot = 0.0
            for idx, val in m_vec.items():
                if idx in profile_vec:
                    dot += val * profile_vec[idx]

            m_norm = self.movie_norms.get(m_id, 1.0)
            sim = dot / (profile_norm * m_norm)
            scored.append((m_id, sim))

        scored.sort(key=lambda x: x[1], reverse=True)

        # 3. Format results
        results = []
        for m_id, score in scored[:top_n]:
            movie = self.dataset.movies[m_id]
            results.append(
                RecommendationResult(
                    movie=movie,
                    score=round(score, 4),
                    stage="Content-Based (User-Profile)",
                    explanation=f"Matches your high-rated genres ({movie.genre_string})"
                )
            )
        return results
