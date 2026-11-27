# 🎬 Movie Recommendation System (Netflix & YouTube Architecture)

An end-to-end, production-grade Movie Recommendation System implementing **Content-Based Filtering**, **Collaborative Filtering (SVD & Item-Item)**, and a **Two-Stage Hybrid Funnel Pipeline** modeled directly after modern industry architectures like **Netflix** and **YouTube**.

---

## 🏗️ Architecture: How YouTube & Netflix Recommend Content

When YouTube or Netflix recommends videos to millions of active users, they cannot afford to run complex deep neural networks or matrix factorizations across the entire library of millions of titles in real-time. Instead, they use a **multi-stage recommendation funnel**:

```
      [ Entire Catalog: Millions / Thousands of Movies ]
                              │
                              ▼
        ┌───────────────────────────────────────────┐
        │       STAGE 1: CANDIDATE GENERATION       │  <- Fast Retrieval (High Recall, Low Latency)
        │                (Retrieval)                │  <- Content-Based + SVD / Two-Tower embeddings
        └───────────────────────────────────────────┘  <- Reduces catalog to ~50-200 candidates
                              │
                              ▼
        ┌───────────────────────────────────────────┐
        │        STAGE 2: SCORING & RANKING         │  <- Heavyweight Scoring Function
        │                 (Ranking)                 │  <- Predicted rating, taste similarity, quality
        └───────────────────────────────────────────┘  <- Sorts candidates with high precision
                              │
                              ▼
        ┌───────────────────────────────────────────┐
        │       STAGE 3: RE-RANKING & DIVERSITY     │  <- Business Rules & Experience Optimizations
        │             (Diversity & Rules)           │  <- Filter seen items, genre-capping (MMR),
        └───────────────────────────────────────────┘     serendipity/exploration injection
                              │
                              ▼
        [ Final Personalized Recommendation Reel with Explanations ]
```

---

## 📋 Step-by-Step Industrial Implementation Plan

Following the battle-tested roadmap from **YouTube** (*Covington et al., "Deep Neural Networks for YouTube Recommendations"*) and **Netflix** (*Gomez-Uribe & Hunt, ACM TMIS*):

### Step 1: Data Modeling & Feature Ingestion
- **Item Metadata**: Title, release year, genres (`Action|Sci-Fi`), synopsis/keywords, directors/cast.
- **User Interactions**: Explicit ratings ($1.0 - 5.0$), implicit signals (watch completion rate, clicks, search queries, dwell time).
- **Inverted Indices**: Fast index maps from `user_id -> rated_movies` and `movie_id -> user_ratings`.

### Step 2: Content-Based Filtering Engine
- Converts movie genres and plot synopses into high-dimensional TF-IDF feature vectors.
- Computes pairwise **Cosine Similarity**:
  $$\text{CosineSim}(A, B) = \frac{A \cdot B}{\|A\|_2 \|B\|_2}$$
- Supports:
  - **"More Like This"**: Recommends movies conceptually and thematically closest to a selected movie.
  - **User Taste Profile**: A weighted centroid vector of the user's highest-rated movies to match against unrated titles.

### Step 3: Collaborative Filtering Engine
- Discovers latent taste affinities across the user community:
  1. **Item-Based Collaborative Filtering (Item-Item CF)**:
     - Calculates adjusted cosine similarity between movie rating vectors.
     - Predicts score: $\hat{r}_{u, i} = \frac{\sum_{j \in \text{Rated}(u)} \text{sim}(i, j) \cdot r_{u, j}}{\sum_{j \in \text{Rated}(u)} |\text{sim}(i, j)|}$
  2. **Matrix Factorization (Funk SVD)**:
     - Decomposes sparse rating matrix $R \approx P \cdot Q^T$ with latent factors ($K=8$) and biases:
       $$\hat{r}_{u, i} = \mu + b_u + b_i + \mathbf{p}_u \cdot \mathbf{q}_i$$
     - Optimized via Stochastic Gradient Descent (SGD) with $L_2$ regularization.

### Step 4: Multi-Stage Hybrid Pipeline
- **Retrieval / Candidate Generation**:
  - Pool A: Top predicted items from SVD Matrix Factorization.
  - Pool B: Top items matching User Content Profile.
  - Pool C: "Because You Watched" items similar to the user's top-rated movie.
  - Filters out already watched / rated titles immediately.
- **Scoring & Ranking**:
  - Blends collaborative score, content affinity, and global item quality:
    $$\text{FinalScore} = 0.50 \cdot \text{NormSVD} + 0.35 \cdot \text{ContentSim} + 0.15 \cdot \text{ItemQuality}$$
- **Re-ranking & Diversity Filter (Business Rules)**:
  - **Genre Capping**: Limits dominant genres to at most 2 items in top 5 to prevent monotonous recommendations ("filter bubbles").
  - **Serendipity / Exploration Slot**: Injects 1 high-quality movie from an unexplored adjacent genre to keep feeds exciting.

### Step 5: Explainability & UI Presentation
- Attaches transparent human-readable explanations to every recommendation:
  - *"Because you loved 'Inception' • 94.2% Match"*
  - *"Top Hybrid Pick • Predicted 4.8★ • Matches Sci-Fi"*

---

## 📂 Project Structure

```
movie-recommendation/
├── README.md               # Architecture, plan, and guide
├── requirements.txt        # Optional scaling dependencies
├── data/
│   ├── movies.csv          # Catalog with genres and descriptions
│   └── ratings.csv         # User ratings matrix (multiple distinct personas)
├── recommender/
│   ├── __init__.py         # Package exports
│   ├── models.py           # Data models (Movie, Rating, Dataset loader)
│   ├── content_based.py    # TF-IDF & Cosine Similarity engine
│   ├── collaborative.py    # Item-Item CF & SVD Matrix Factorization
│   └── pipeline.py         # YouTube/Netflix 3-Stage Hybrid Engine
├── main.py                 # Interactive CLI & Showcase Demo
└── tests/
    └── test_recommenders.py# Comprehensive unit test suite
```

---

## 🚀 Quickstart & Usage

### 1. Requirements
The system is built to run out-of-the-box on **Python 3.8+** using standard library components (no external C-extensions required), with optional support for `pandas` / `numpy` / `scikit-learn` if installed.

### 2. Run the Showcase Demo
To run the automated persona showcase demonstrating watch reels for Sci-Fi, Animation, and Crime/Drama personas:
```bash
python3 main.py --showcase
```

### 3. Run the Interactive CLI
```bash
python3 main.py
```
From the interactive menu:
- `1`: Run Full Multi-Stage Reel for any User ID (1 to 10).
- `2`: Search "More Like This" for any title (e.g. *Inception*, *The Godfather*, *Toy Story*).
- `3`: View SVD rating predictions.
- `4`: Inspect user watch history.

### 4. Direct CLI Commands
```bash
# Get recommendations for User 1
python3 main.py --user 1

# Get movies similar to "The Matrix"
python3 main.py --similar "The Matrix"
```

### 5. Run Unit Tests
```bash
python3 -m unittest discover tests
```
