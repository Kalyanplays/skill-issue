"""
Collaborative Filtering Recommendation Engines.
Implements:
1. Item-Based Collaborative Filtering (Adjusted Cosine Similarity)
2. Matrix Factorization (SVD Latent Factor Model with User/Item Biases via SGD)
"""

from typing import List, Dict, Tuple, Optional
import math
import random
from .models import Dataset, Movie, RecommendationResult


class ItemItemCollaborativeRecommender:
    """
    Item-Based Collaborative Filtering.
    Calculates similarity between items based on co-ratings by users.
    Predicts missing ratings using weighted averages of ratings of similar items.
    """

    def __init__(self, dataset: Dataset, min_common_users: int = 1):
        self.dataset = dataset
        self.min_common_users = min_common_users
        self.item_similarity_cache: Dict[Tuple[int, int], float] = {}

    def compute_item_similarity(self, m1: int, m2: int) -> float:
        """
        Computes Pearson / Adjusted Cosine similarity between two items
        based on users who rated both.
        """
        pair_key = (min(m1, m2), max(m1, m2))
        if pair_key in self.item_similarity_cache:
            return self.item_similarity_cache[pair_key]

        users1 = self.dataset.movie_ratings.get(m1, {})
        users2 = self.dataset.movie_ratings.get(m2, {})

        common_users = set(users1.keys()).intersection(set(users2.keys()))
        if len(common_users) < self.min_common_users:
            self.item_similarity_cache[pair_key] = 0.0
            return 0.0

        # Mean-centered (Adjusted Cosine) ratings
        m1_vals = [users1[u] for u in common_users]
        m2_vals = [users2[u] for u in common_users]

        mean1 = sum(m1_vals) / len(m1_vals)
        mean2 = sum(m2_vals) / len(m2_vals)

        numerator = sum((users1[u] - mean1) * (users2[u] - mean2) for u in common_users)
        denom1 = math.sqrt(sum((users1[u] - mean1) ** 2 for u in common_users))
        denom2 = math.sqrt(sum((users2[u] - mean2) ** 2 for u in common_users))

        if denom1 == 0 or denom2 == 0:
            sim = 0.0
        else:
            sim = numerator / (denom1 * denom2)

        self.item_similarity_cache[pair_key] = sim
        return sim

    def predict_rating(self, user_id: int, movie_id: int, top_k_neighbors: int = 5) -> float:
        """
        Predicts user_id's rating for movie_id using top-k most similar items
        rated by user_id.
        """
        user_ratings = self.dataset.get_user_rated_movies(user_id)
        if not user_ratings:
            return self.dataset.get_average_rating(movie_id)

        similarities: List[Tuple[int, float, float]] = []
        for rated_id, rating in user_ratings.items():
            if rated_id == movie_id:
                continue
            sim = self.compute_item_similarity(movie_id, rated_id)
            if sim > 0:
                similarities.append((rated_id, sim, rating))

        if not similarities:
            return self.dataset.get_average_rating(movie_id)

        # Take top-k similar items
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_neighbors = similarities[:top_k_neighbors]

        weighted_sum = sum(sim * rating for _, sim, rating in top_neighbors)
        sum_of_weights = sum(sim for _, sim, _ in top_neighbors)

        if sum_of_weights == 0:
            return self.dataset.get_average_rating(movie_id)

        return weighted_sum / sum_of_weights

    def recommend_for_user(self, user_id: int, top_n: int = 5) -> List[RecommendationResult]:
        """Recommends unrated movies with highest predicted collaborative score."""
        user_ratings = self.dataset.get_user_rated_movies(user_id)
        candidates = [m_id for m_id in self.dataset.movies if m_id not in user_ratings]

        predictions = []
        for m_id in candidates:
            score = self.predict_rating(user_id, m_id)
            predictions.append((m_id, score))

        predictions.sort(key=lambda x: x[1], reverse=True)

        results = []
        for m_id, score in predictions[:top_n]:
            movie = self.dataset.movies[m_id]
            results.append(
                RecommendationResult(
                    movie=movie,
                    score=round(score, 2),
                    stage="Collaborative Filtering (Item-Item)",
                    explanation=f"Users who rated like you loved this (Predicted: {score:.1f}/5.0)"
                )
            )
        return results


class MatrixFactorizationSVD:
    """
    Funk SVD (Matrix Factorization) Recommender.
    Learns latent factors for Users and Movies + Biases via Stochastic Gradient Descent (SGD).
    Netflix Prize classic baseline.
    """

    def __init__(self, dataset: Dataset, n_factors: int = 8, lr: float = 0.01,
                 reg: float = 0.05, n_epochs: int = 50, random_seed: int = 42):
        self.dataset = dataset
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_seed = random_seed

        self.global_mean: float = 3.0
        self.user_biases: Dict[int, float] = {}
        self.item_biases: Dict[int, float] = {}
        self.user_factors: Dict[int, List[float]] = {}
        self.item_factors: Dict[int, List[float]] = {}

        self.train()

    def train(self):
        """Fits latent factors using SGD."""
        random.seed(self.random_seed)
        self.global_mean = self.dataset.get_global_mean_rating()

        all_user_ids = list(self.dataset.user_ratings.keys())
        all_movie_ids = list(self.dataset.movies.keys())

        # Initialize biases to 0
        self.user_biases = {u: 0.0 for u in all_user_ids}
        self.item_biases = {m: 0.0 for m in all_movie_ids}

        # Initialize latent factor vectors with small random values
        scale = 1.0 / math.sqrt(self.n_factors)
        self.user_factors = {
            u: [random.uniform(-scale, scale) for _ in range(self.n_factors)]
            for u in all_user_ids
        }
        self.item_factors = {
            m: [random.uniform(-scale, scale) for _ in range(self.n_factors)]
            for m in all_movie_ids
        }

        # Run SGD
        ratings_list = list(self.dataset.ratings)
        for epoch in range(self.n_epochs):
            random.shuffle(ratings_list)
            for r in ratings_list:
                u, m, actual = r.user_id, r.movie_id, r.rating
                pred = self.predict(u, m)
                err = actual - pred

                # Update biases
                self.user_biases[u] += self.lr * (err - self.reg * self.user_biases[u])
                self.item_biases[m] += self.lr * (err - self.reg * self.item_biases[m])

                # Update latent factors
                p_u = self.user_factors[u]
                q_m = self.item_factors[m]

                for f in range(self.n_factors):
                    p_uf = p_u[f]
                    q_mf = q_m[f]
                    p_u[f] += self.lr * (err * q_mf - self.reg * p_uf)
                    q_m[f] += self.lr * (err * p_uf - self.reg * q_mf)

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predicts rating using baseline biases + latent factor dot product."""
        # Handle unseen users or items gracefully
        u_bias = self.user_biases.get(user_id, 0.0)
        m_bias = self.item_biases.get(movie_id, 0.0)

        p_u = self.user_factors.get(user_id)
        q_m = self.item_factors.get(movie_id)

        interaction = 0.0
        if p_u is not None and q_m is not None:
            interaction = sum(p_u[f] * q_m[f] for f in range(self.n_factors))

        est = self.global_mean + u_bias + m_bias + interaction
        # Clip to valid rating range [0.5, 5.0]
        return max(0.5, min(5.0, est))

    def recommend_for_user(self, user_id: int, top_n: int = 5) -> List[RecommendationResult]:
        """Recommends top unseen movies ranked by predicted rating."""
        user_ratings = self.dataset.get_user_rated_movies(user_id)
        unseen = [m for m in self.dataset.movies if m not in user_ratings]

        scores = []
        for m_id in unseen:
            pred = self.predict(user_id, m_id)
            scores.append((m_id, pred))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for m_id, score in scores[:top_n]:
            movie = self.dataset.movies[m_id]
            results.append(
                RecommendationResult(
                    movie=movie,
                    score=round(score, 2),
                    stage="Collaborative (SVD Matrix Factorization)",
                    explanation=f"Latent taste affinity match (Predicted: {score:.2f}★)"
                )
            )
        return results
