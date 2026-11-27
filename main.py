#!/usr/bin/env python3
"""
Movie Recommendation System - Interactive CLI & Pipeline Demo.
Showcases Content-Based Filtering, Collaborative Filtering (SVD),
and a YouTube/Netflix-style Multi-Stage Hybrid Pipeline.
"""

import sys
import os
from recommender.models import Dataset
from recommender.content_based import ContentBasedRecommender
from recommender.collaborative import ItemItemCollaborativeRecommender, MatrixFactorizationSVD
from recommender.pipeline import TwoStageRecommenderPipeline


def print_banner():
    print("=" * 80)
    print("🎬  MOVIE RECOMMENDATION SYSTEM")
    print("    Architecture: Netflix & YouTube Multi-Stage Hybrid Funnel")
    print("    Techniques: Content-Based (TF-IDF + Cosine Sim) & Collaborative (Funk SVD)")
    print("=" * 80)


def print_user_profile(dataset: Dataset, user_id: int):
    ratings = dataset.get_user_rated_movies(user_id)
    if not ratings:
        print(f"\nUser {user_id} has no ratings on file.")
        return

    print(f"\n👤 [USER {user_id} WATCH HISTORY & RATINGS]")
    print("-" * 75)
    print(f"{'Rating':<8} | {'Title':<30} | {'Genres'}")
    print("-" * 75)
    # Sort by rating descending
    sorted_ratings = sorted(ratings.items(), key=lambda x: x[1], reverse=True)
    for m_id, score in sorted_ratings:
        movie = dataset.movies[m_id]
        stars = "★" * int(score) + ("½" if score % 1 >= 0.5 else "")
        print(f"{stars:<8} | {movie.title:<30} | {movie.genre_string}")
    print("-" * 75)


def print_recommendation_table(title: str, results):
    print(f"\n🎯 {title}")
    print("=" * 82)
    print(f"{'Rank':<5} | {'Score':<10} | {'Title':<28} | {'Year':<6} | {'Reason / Explanation'}")
    print("-" * 82)
    for idx, r in enumerate(results, start=1):
        if r.score > 5.0:
            score_display = f"{r.score:.1f}%"
        elif "Content-Based" in r.stage or "Similarity" in r.stage:
            score_display = f"{r.score * 100:.1f}% Sim"
        else:
            score_display = f"{r.score:.2f}★"
        print(f"#{idx:<4} | {score_display:<10} | {r.movie.title:<28} | {r.movie.year:<6} | {r.explanation}")
    print("=" * 82)


def run_persona_showcase(dataset: Dataset, pipeline: TwoStageRecommenderPipeline,
                         content_engine: ContentBasedRecommender, svd_engine: MatrixFactorizationSVD):
    print("\n" + "#" * 80)
    print("🌟 RUNNING PERSONA SHOWCASE: WATCH REELS FOR DIFFERENT VIEWERS")
    print("#" * 80)

    # 1. User 1: The Sci-Fi Buff
    print_user_profile(dataset, user_id=1)
    recs_u1 = pipeline.recommend(user_id=1, top_k=5)
    print_recommendation_table("RECOMMENDED REEL FOR USER 1 (Sci-Fi Aficionado)", recs_u1)

    # 2. User 2: The Animation & Family Movie Lover
    print_user_profile(dataset, user_id=2)
    recs_u2 = pipeline.recommend(user_id=2, top_k=5)
    print_recommendation_table("RECOMMENDED REEL FOR USER 2 (Animation Fan)", recs_u2)

    # 3. User 3: Classic Mob / Crime & Gritty Drama Buff
    print_user_profile(dataset, user_id=3)
    recs_u3 = pipeline.recommend(user_id=3, top_k=5)
    print_recommendation_table("RECOMMENDED REEL FOR USER 3 (Crime / Drama Buff)", recs_u3)

    # 4. Item-to-Item Content-Based Demonstration ("Because You Watched Inception")
    inception = dataset.find_movie_by_title("Inception")
    if inception:
        print("\n" + "-" * 80)
        print("💡 NETFLIX 'MORE LIKE THIS' FEATURE (Content-Based Item Similarity)")
        print(f"Selected Movie: '{inception.title}' ({inception.genre_string})")
        print("-" * 80)
        more_like_this = content_engine.recommend_similar_movies(inception.movie_id, top_n=5)
        print_recommendation_table(f"Movies Similar to '{inception.title}'", more_like_this)


def interactive_menu(dataset: Dataset, pipeline: TwoStageRecommenderPipeline,
                     content_engine: ContentBasedRecommender, svd_engine: MatrixFactorizationSVD):
    while True:
        print("\n" + "=" * 45)
        print("          MAIN MENU")
        print("=" * 45)
        print("1. Run Full Multi-Stage Reel (Netflix/YouTube style for a User)")
        print("2. 'More Like This' (Content-based similarity for any Movie)")
        print("3. Collaborative SVD Rating Predictions for a User")
        print("4. Inspect User Watch History & Ratings")
        print("5. Run Automated Persona Showcase")
        print("6. Exit")
        print("=" * 45)

        try:
            choice = input("Select an option (1-6): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if choice == "1":
            u_input = input("Enter User ID (1-10) [default: 1]: ").strip()
            user_id = int(u_input) if u_input.isdigit() else 1
            print_user_profile(dataset, user_id)
            recs = pipeline.recommend(user_id=user_id, top_k=5)
            print_recommendation_table(f"Personalized Reel for User {user_id}", recs)

        elif choice == "2":
            title_query = input("Enter Movie Title (e.g. Inception, The Matrix, Toy Story): ").strip()
            movie = dataset.find_movie_by_title(title_query)
            if not movie:
                print(f"Movie matching '{title_query}' was not found in dataset.")
            else:
                similar = content_engine.recommend_similar_movies(movie.movie_id, top_n=5)
                print_recommendation_table(f"More Like '{movie.title}' ({movie.genre_string})", similar)

        elif choice == "3":
            u_input = input("Enter User ID (1-10) [default: 1]: ").strip()
            user_id = int(u_input) if u_input.isdigit() else 1
            recs = svd_engine.recommend_for_user(user_id=user_id, top_n=5)
            print_recommendation_table(f"Collaborative SVD Top Predictions for User {user_id}", recs)

        elif choice == "4":
            u_input = input("Enter User ID (1-10) [default: 1]: ").strip()
            user_id = int(u_input) if u_input.isdigit() else 1
            print_user_profile(dataset, user_id)

        elif choice == "5":
            run_persona_showcase(dataset, pipeline, content_engine, svd_engine)

        elif choice == "6":
            print("\nThank you for exploring the Movie Recommendation System! 🍿")
            break
        else:
            print("Invalid choice, please enter a number from 1 to 6.")


def main():
    print_banner()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    movies_path = os.path.join(base_dir, "data", "movies.csv")
    ratings_path = os.path.join(base_dir, "data", "ratings.csv")

    print(f"Loading movie catalog from: {movies_path}")
    print(f"Loading user ratings from:  {ratings_path}")

    dataset = Dataset(movies_path, ratings_path)
    print(f"✓ Loaded {len(dataset.movies)} movies and {len(dataset.ratings)} user ratings across {len(dataset.user_ratings)} users.")

    print("Training Latent Factor SVD collaborative model & indexing TF-IDF content vectors...")
    content_engine = ContentBasedRecommender(dataset)
    svd_engine = MatrixFactorizationSVD(dataset, n_factors=8, n_epochs=50)
    pipeline = TwoStageRecommenderPipeline(dataset)
    print("✓ Models trained and ready for low-latency inference!\n")

    # If flags passed or interactive
    if len(sys.argv) > 1 and sys.argv[1] in ("--demo", "-d", "--showcase"):
        run_persona_showcase(dataset, pipeline, content_engine, svd_engine)
    elif len(sys.argv) > 1 and sys.argv[1] in ("--user", "-u"):
        uid = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
        print_user_profile(dataset, uid)
        recs = pipeline.recommend(user_id=uid, top_k=5)
        print_recommendation_table(f"Personalized Reel for User {uid}", recs)
    elif len(sys.argv) > 1 and sys.argv[1] in ("--similar", "-s"):
        title = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "Inception"
        m = dataset.find_movie_by_title(title)
        if m:
            sims = content_engine.recommend_similar_movies(m.movie_id, top_n=5)
            print_recommendation_table(f"Movies Similar to '{m.title}'", sims)
        else:
            print(f"Movie '{title}' not found.")
    else:
        # Default to showcase if non-interactive terminal, or run showcase first
        if not sys.stdin.isatty():
            run_persona_showcase(dataset, pipeline, content_engine, svd_engine)
        else:
            interactive_menu(dataset, pipeline, content_engine, svd_engine)


if __name__ == "__main__":
    main()
