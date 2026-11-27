"""
Movie Recommendation System Package.
Includes Content-Based, Collaborative Filtering (Item-Item & SVD),
and Netflix/YouTube multi-stage pipeline architectures.
"""

from .models import Movie, Rating, RecommendationResult, Dataset
from .content_based import ContentBasedRecommender
from .collaborative import ItemItemCollaborativeRecommender, MatrixFactorizationSVD
from .pipeline import TwoStageRecommenderPipeline

__all__ = [
    "Movie",
    "Rating",
    "RecommendationResult",
    "Dataset",
    "ContentBasedRecommender",
    "ItemItemCollaborativeRecommender",
    "MatrixFactorizationSVD",
    "TwoStageRecommenderPipeline",
]
