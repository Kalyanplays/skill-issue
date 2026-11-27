"""
YouTube & Netflix Style Multi-Stage Recommendation Pipeline.

Architecture:
  [ Millions / Hundreds of Items ]
                 │
                 ▼
     ┌───────────────────────┐
     │ STAGE 1: RETRIEVAL    │  <- Content-based + Collaborative Filtering
     │ (Candidate Generation)│  <- High Recall, Low Latency
     └───────────────────────┘
                 │ (10 - 30 Candidates)
                 ▼
     ┌───────────────────────┐
     │ STAGE 2: RANKING      │  <- Scoring function combining SVD predicted rating,
     │ (Fine-Grained Scoring)│     content similarity, and global item quality
     └───────────────────────┘
                 │ (Ranked Candidates)
                 ▼
     ┌───────────────────────┐
     │ STAGE 3: RE-RANKING   │  <- Business rules, seen-item filtering,
     │ (Diversity & Explore) │     genre-capping (MMR), serendipity injection
     └───────────────────────┘
                 │
                 ▼
     [ Final Personalized Reel with Explanations ]
"""

from typing import List, Dict, Set, Optional
from .models import Dataset, Movie, RecommendationResult
from .content_based import ContentBasedRecommender
from .collaborative import ItemItemCollaborativeRecommender, MatrixFactorizationSVD


class TwoStageRecommenderPipeline:
    """
    Industrial-grade hybrid recommendation pipeline patterned after YouTube & Netflix.
    """

    def __init__(self, dataset: Dataset,
                 collaborative_weight: float = 0.50,
                 content_weight: float = 0.35,
                 quality_weight: float = 0.15):
        self.dataset = dataset
        self.collab_weight = collaborative_weight
        self.content_weight = content_weight
        self.quality_weight = quality_weight

        # Underlying models
        self.content_engine = ContentBasedRecommender(dataset)
        self.item_cf_engine = ItemItemCollaborativeRecommender(dataset)
        self.svd_engine = MatrixFactorizationSVD(dataset)

    # =========================================================================
    # STAGE 1: CANDIDATE GENERATION (RETRIEVAL)
    # =========================================================================
    def generate_candidates(self, user_id: int, pool_size_per_source: int = 12) -> Dict[int, Dict[str, float]]:
        """
        Retrieves candidate movies from multiple orthogonal sources:
          1. Collaborative Filtering (Latent Factor Model / SVD)
          2. Content-Based User Taste Profile
          3. 'Because You Watched' (Item-Item CF on user's highest rated movie)
        Filters out already watched movies immediately.
        """
        user_ratings = self.dataset.get_user_rated_movies(user_id)
        candidates: Dict[int, Dict[str, float]] = {}

        def add_candidate(m_id: int, source_name: str, score: float):
            if m_id in user_ratings:
                return  # Filter already watched
            if m_id not in candidates:
                candidates[m_id] = {
                    "svd_score": 0.0,
                    "content_score": 0.0,
                    "sources": []
                }
            candidates[m_id]["sources"].append(source_name)

        # Source 1: SVD Collaborative Filtering Top Picks
        svd_results = self.svd_engine.recommend_for_user(user_id, top_n=pool_size_per_source)
        for res in svd_results:
            add_candidate(res.movie.movie_id, "Collaborative_SVD", res.score)
            candidates[res.movie.movie_id]["svd_score"] = res.score

        # Source 2: Content-Based User Taste Profile
        content_results = self.content_engine.recommend_for_user_profile(user_id, top_n=pool_size_per_source)
        for res in content_results:
            add_candidate(res.movie.movie_id, "Content_Profile", res.score)
            candidates[res.movie.movie_id]["content_score"] = res.score

        # Source 3: 'Because You Watched' your favorite title
        if user_ratings:
            top_favorite_id = max(user_ratings.keys(), key=lambda k: user_ratings[k])
            similar_to_favorite = self.content_engine.recommend_similar_movies(top_favorite_id, top_n=6)
            fav_title = self.dataset.movies[top_favorite_id].title
            for res in similar_to_favorite:
                add_candidate(res.movie.movie_id, f"Because_You_Liked_{fav_title}", res.score)

        return candidates

    # =========================================================================
    # STAGE 2: SCORING & RANKING
    # =========================================================================
    def rank_candidates(self, user_id: int, candidates: Dict[int, Dict[str, float]]) -> List[Dict]:
        """
        Calculates a unified composite ranking score for every candidate.
        Composite Score = w_collab * SVD + w_content * ContentSim + w_quality * GlobalAvg
        """
        ranked_list = []

        for m_id, info in candidates.items():
            movie = self.dataset.movies[m_id]

            # 1. Collaborative SVD score (normalized to 0.0 - 1.0 from [1.0, 5.0])
            svd_pred = self.svd_engine.predict(user_id, m_id)
            norm_svd = max(0.0, min(1.0, (svd_pred - 1.0) / 4.0))

            # 2. Content similarity score [0.0, 1.0]
            content_sim = info.get("content_score", 0.0)
            if content_sim == 0.0:
                # Calculate directly if not present from candidate stage
                user_ratings = self.dataset.get_user_rated_movies(user_id)
                top_favs = [m for m, r in user_ratings.items() if r >= 4.0]
                if top_favs:
                    content_sim = max(self.content_engine.compute_similarity(m_id, fav) for fav in top_favs)

            # 3. Global item quality / average rating score [0.0, 1.0]
            avg_rating = self.dataset.get_average_rating(m_id)
            norm_quality = max(0.0, min(1.0, (avg_rating - 1.0) / 4.0))

            # Weighted combination
            composite_score = (
                self.collab_weight * norm_svd +
                self.content_weight * content_sim +
                self.quality_weight * norm_quality
            )

            # Convert to a 100-point Netflix/YouTube relevance match %
            match_percentage = round(composite_score * 100.0, 1)

            ranked_list.append({
                "movie": movie,
                "score": match_percentage,
                "svd_predicted_rating": round(svd_pred, 2),
                "content_sim": round(content_sim, 3),
                "avg_rating": round(avg_rating, 2),
                "sources": list(set(info["sources"]))
            })

        # Sort descending by composite score
        ranked_list.sort(key=lambda x: x["score"], reverse=True)
        return ranked_list

    # =========================================================================
    # STAGE 3: RE-RANKING, DIVERSITY & BUSINESS RULES
    # =========================================================================
    def apply_diversity_and_business_rules(
        self, ranked_candidates: List[Dict],
        final_k: int = 5,
        max_per_primary_genre: int = 2,
        enable_exploration: bool = True
    ) -> List[RecommendationResult]:
        """
        Applies Netflix-style genre-capping and YouTube exploration injection:
          - Prevents filter bubble (e.g., at most 2 movies with the same primary genre in top 5).
          - Injects serendipity (exploration of an adjacent high-rated genre).
          - Generates human-readable, transparent explanation badges.
        """
        selected: List[Dict] = []
        genre_counts: Dict[str, int] = {}
        deferred: List[Dict] = []

        # 1. Greedy selection with genre diversity constraints
        for item in ranked_candidates:
            movie = item["movie"]
            primary_genre = movie.genres[0] if movie.genres else "General"
            current_count = genre_counts.get(primary_genre, 0)

            if current_count < max_per_primary_genre:
                selected.append(item)
                genre_counts[primary_genre] = current_count + 1
            else:
                deferred.append(item)

            if len(selected) >= (final_k - 1 if enable_exploration else final_k):
                break

        # 2. Exploration / Serendipity Injection (YouTube style)
        # If enabled and we have space, pick the highest quality movie from a completely unseen genre
        if enable_exploration and len(selected) < final_k:
            chosen_genres = set(genre_counts.keys())
            exploratory_candidate = None

            for item in ranked_candidates:
                if item in selected:
                    continue
                item_primary = item["movie"].genres[0] if item["movie"].genres else "General"
                if item_primary not in chosen_genres and item["avg_rating"] >= 4.0:
                    exploratory_candidate = item
                    break

            if exploratory_candidate:
                selected.append(exploratory_candidate)
            elif deferred:
                selected.append(deferred[0])

        # Fill any remaining slots if needed
        while len(selected) < final_k and deferred:
            cand = deferred.pop(0)
            if cand not in selected:
                selected.append(cand)

        # 3. Format final results with transparent explanations
        final_results: List[RecommendationResult] = []
        for idx, item in enumerate(selected[:final_k]):
            movie = item["movie"]
            sources = item["sources"]

            # Generate natural language explanation
            if any("Because_You_Liked" in s for s in sources):
                ref = [s for s in sources if "Because_You_Liked" in s][0].replace("Because_You_Liked_", "")
                explanation = f"Because you loved '{ref}' • {item['score']}% Taste Match"
            elif "Collaborative_SVD" in sources and "Content_Profile" in sources:
                explanation = f"Top Hybrid Pick • Predicted {item['svd_predicted_rating']}★ • Matches {movie.genres[0]}"
            elif "Content_Profile" in sources:
                explanation = f"Matches your preferred genres ({movie.genre_string}) • {item['score']}% Match"
            else:
                explanation = f"Trending with viewers of similar taste • {item['svd_predicted_rating']}★ Predicted"

            final_results.append(
                RecommendationResult(
                    movie=movie,
                    score=item["score"],
                    stage=f"Stage 3 (Rank #{idx + 1})",
                    explanation=explanation
                )
            )

        return final_results

    # =========================================================================
    # END-TO-END PIPELINE ENTRY POINT
    # =========================================================================
    def recommend(self, user_id: int, top_k: int = 5) -> List[RecommendationResult]:
        """Runs the complete YouTube/Netflix 3-stage recommendation flow."""
        # 1. Candidate Retrieval
        candidates = self.generate_candidates(user_id=user_id, pool_size_per_source=12)

        # 2. Fine-Grained Ranking & Scoring
        ranked = self.rank_candidates(user_id=user_id, candidates=candidates)

        # 3. Diversity Re-ranking & Business Rules
        final_recommendations = self.apply_diversity_and_business_rules(
            ranked_candidates=ranked,
            final_k=top_k,
            max_per_primary_genre=2,
            enable_exploration=True
        )

        return final_recommendations
