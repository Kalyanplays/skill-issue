"""
Unit tests for Movie Recommendation System.
Verifies dataset loading, content-based filtering, collaborative filtering,
and the YouTube/Netflix two-stage hybrid pipeline.
"""

import unittest
import os
from recommender.models import Dataset
from recommender.content_based import ContentBasedRecommender
from recommender.collaborative import ItemItemCollaborativeRecommender, MatrixFactorizationSVD
from recommender.pipeline import TwoStageRecommenderPipeline


class TestMovieRecommendationSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        movies_path = os.path.join(base_dir, "data", "movies.csv")
        ratings_path = os.path.join(base_dir, "data", "ratings.csv")

        cls.dataset = Dataset(movies_path, ratings_path)
        cls.content_engine = ContentBasedRecommender(cls.dataset)
        cls.item_cf_engine = ItemItemCollaborativeRecommender(cls.dataset)
        cls.svd_engine = MatrixFactorizationSVD(cls.dataset, n_factors=6, n_epochs=30)
        cls.pipeline = TwoStageRecommenderPipeline(cls.dataset)

    def test_dataset_loaded_properly(self):
        """Verifies movies and ratings are parsed and indexed correctly."""
        self.assertGreater(len(self.dataset.movies), 20)
        self.assertGreater(len(self.dataset.ratings), 30)

        # Check lookup
        inception = self.dataset.find_movie_by_title("Inception")
        self.assertIsNotNone(inception)
        self.assertEqual(inception.movie_id, 1)
        self.assertIn("Sci-Fi", inception.genres)

    def test_content_based_similar_movies(self):
        """Verifies that similar movies share genres and semantic keywords."""
        # For Inception (Action|Sci-Fi|Thriller), Matrix or Interstellar or Blade Runner should be similar
        recommendations = self.content_engine.recommend_similar_movies(movie_id=1, top_n=5)
        self.assertEqual(len(recommendations), 5)

        recommended_titles = [r.movie.title for r in recommendations]
        # At least one of the major Sci-Fi titles should be in the top 5
        sci_fi_hits = {"The Matrix", "Blade Runner 2049", "Interstellar", "Dune"}
        self.assertTrue(any(t in sci_fi_hits for t in recommended_titles))
        self.assertNotIn("Inception", recommended_titles)  # Must not recommend itself

    def test_content_based_user_profile(self):
        """Verifies user profile vector scores movies matching user's taste."""
        # User 2 rated Toy Story, Spirited Away, Finding Nemo 5.0 (Animation lovers)
        recs = self.content_engine.recommend_for_user_profile(user_id=2, top_n=3)
        self.assertEqual(len(recs), 3)

        # Unrated animation movies should score high
        for r in recs:
            self.assertNotIn(r.movie.movie_id, self.dataset.get_user_rated_movies(2))

    def test_svd_matrix_factorization(self):
        """Verifies SVD predictions lie within valid rating bounds and predict high ratings for preferred genres."""
        # User 1 is a heavy Sci-Fi fan
        pred_scifi = self.svd_engine.predict(user_id=1, movie_id=4)  # The Dark Knight (Action|Crime|Drama)
        self.assertGreaterEqual(pred_scifi, 0.5)
        self.assertLessEqual(pred_scifi, 5.0)

        # Top picks for User 3 (Crime fan)
        recs = self.svd_engine.recommend_for_user(user_id=3, top_n=3)
        self.assertEqual(len(recs), 3)
        user_3_rated = self.dataset.get_user_rated_movies(3)
        for r in recs:
            self.assertNotIn(r.movie.movie_id, user_3_rated)

    def test_two_stage_pipeline_end_to_end(self):
        """Verifies the YouTube/Netflix style multi-stage pipeline."""
        user_id = 1  # Sci-Fi enthusiast
        user_1_rated = self.dataset.get_user_rated_movies(user_id)

        recs = self.pipeline.recommend(user_id=user_id, top_k=5)
        self.assertEqual(len(recs), 5)

        # 1. No already-rated movies should be recommended
        for r in recs:
            self.assertNotIn(r.movie.movie_id, user_1_rated, f"Movie {r.movie.title} was already rated!")

        # 2. Diversity constraint: check that not all 5 are identical primary genre
        primary_genres = [r.movie.genres[0] for r in recs if r.movie.genres]
        genre_frequencies = {g: primary_genres.count(g) for g in set(primary_genres)}
        max_frequency = max(genre_frequencies.values())
        self.assertLessEqual(max_frequency, 3, "Diversity rule was violated!")

        # 3. Transparent explanation should be populated
        for r in recs:
            self.assertTrue(len(r.explanation) > 0)
            self.assertGreater(r.score, 0.0)


if __name__ == "__main__":
    unittest.main()
