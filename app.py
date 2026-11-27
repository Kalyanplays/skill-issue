"""
app.py — CineMatch · Netflix-Style Movie Recommendation Web UI
Fixed: HTML entities escaped, f-string expressions pre-computed.
"""

import os
import sys
import html as html_module
import streamlit as st

st.set_page_config(
    page_title="🎬 CineMatch · Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# ─────────────────────── CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.stApp{background:#0d0d0d;color:#e5e5e5;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:0 2rem 3rem 2rem;max-width:100%;}

/* ── HERO ── */
.hero{position:relative;width:100%;min-height:460px;border-radius:18px;
      overflow:hidden;margin-bottom:2rem;display:flex;align-items:flex-end;}
.hero-bg{position:absolute;inset:0;background-size:cover;
         background-position:center top;filter:brightness(0.45);}
.hero-grad{position:absolute;inset:0;
           background:linear-gradient(to top,#0d0d0d 0%,transparent 60%),
                       linear-gradient(to right,#0d0d0d 0%,transparent 55%);}
.hero-body{position:relative;padding:2.5rem 3rem;max-width:55%;}
.hero-badge{display:inline-block;background:#e50914;color:#fff;
            font-size:11px;font-weight:700;letter-spacing:2px;
            padding:4px 10px;border-radius:4px;margin-bottom:12px;text-transform:uppercase;}
.hero-title{font-size:3rem;font-weight:900;line-height:1.1;color:#fff;
            text-shadow:2px 2px 10px rgba(0,0,0,.8);margin:0 0 10px;}
.hero-year{color:#aaa;font-size:14px;margin-bottom:10px;}
.hero-desc{color:#bbb;font-size:15px;line-height:1.6;margin-bottom:16px;}
.hero-rating{color:#f5c518;font-size:18px;}

/* ── SECTION HEADER ── */
.sec-hdr{font-size:1.25rem;font-weight:700;color:#fff;
         margin:2rem 0 1rem;display:flex;align-items:center;gap:8px;}
.sec-hdr .red{color:#e50914;}

/* ── MOVIE CARD ── */
.mcard{position:relative;border-radius:10px;overflow:hidden;
       background:#1a1a1a;box-shadow:0 4px 20px rgba(0,0,0,.5);
       transition:transform .25s,box-shadow .25s;cursor:pointer;}
.mcard:hover{transform:scale(1.06) translateY(-4px);
             box-shadow:0 12px 35px rgba(0,0,0,.8);z-index:10;}
.mcard img{width:100%;aspect-ratio:2/3;object-fit:cover;display:block;}
.mcard-ph{width:100%;aspect-ratio:2/3;display:flex;flex-direction:column;
          align-items:center;justify-content:center;padding:12px;
          text-align:center;font-size:14px;font-weight:700;
          color:#fff;line-height:1.4;}
.mcard-ov{position:absolute;bottom:0;left:0;right:0;
          background:linear-gradient(to top,rgba(0,0,0,.95) 0%,transparent 100%);
          padding:40px 10px 10px;}
.mcard-ttl{font-size:12px;font-weight:700;color:#fff;
           white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.mcard-sub{font-size:11px;color:#aaa;margin-top:2px;}
.mcard-stars{color:#f5c518;}
.rank-pin{position:absolute;top:8px;left:8px;background:#e50914;color:#fff;
          font-size:11px;font-weight:900;width:26px;height:26px;
          border-radius:50%;display:flex;align-items:center;justify-content:center;
          box-shadow:0 2px 8px rgba(0,0,0,.5);}
.match-pin{position:absolute;top:8px;right:8px;background:rgba(0,180,80,.9);
           color:#fff;font-size:10px;font-weight:700;
           padding:2px 7px;border-radius:4px;}
.why-lbl{font-size:11px;color:#4ade80;font-style:italic;
         padding:4px 8px 6px;min-height:22px;}

/* ── GENRE PILL ── */
.gpill{display:inline-block;background:rgba(255,255,255,.08);
       border:1px solid rgba(255,255,255,.12);color:#ccc;
       border-radius:20px;padding:2px 9px;font-size:11px;margin:2px;}

/* ── NAV ── */
.navbar{display:flex;align-items:center;gap:2rem;padding:1.2rem 0 1.5rem;}
.nav-logo{font-size:1.8rem;font-weight:900;color:#e50914;letter-spacing:-1px;}
.nav-item{color:#ccc;font-size:14px;font-weight:500;}

/* ── STAT CARD ── */
.scard{background:linear-gradient(135deg,#1a1a2e,#16213e);
       border:1px solid rgba(255,255,255,.07);border-radius:12px;
       padding:20px;text-align:center;}
.scard-num{font-size:2.2rem;font-weight:900;color:#e50914;}
.scard-lbl{font-size:12px;color:#888;margin-top:4px;}

/* ── PROFILE BOX ── */
.prof-box{background:rgba(255,255,255,.04);border-radius:12px;
          padding:16px 20px;margin-bottom:20px;
          border:1px solid rgba(255,255,255,.07);}

/* ── Streamlit overrides ── */
.stButton>button{background:#e50914!important;color:#fff!important;
                 border:none!important;border-radius:8px!important;
                 font-weight:600!important;}
.stButton>button:hover{background:#c40812!important;}
div[data-testid="stTab"] button{color:#888!important;}
div[data-testid="stTab"] button[aria-selected="true"]{color:#fff!important;
  border-bottom-color:#e50914!important;}
.stTextInput input,.stNumberInput input{
  background:#1a1a1a!important;color:#fff!important;
  border:1px solid #333!important;border-radius:8px!important;}
.stSelectbox>div>div{background:#1a1a1a!important;color:#fff!important;}
</style>
""", unsafe_allow_html=True)

# ─────────────────── Genre gradients ─────────────────────────────────────────
GENRE_GRAD = {
    "Action":      ("#8b0000", "#c0392b", "🔥"),
    "Adventure":   ("#1a5276", "#2980b9", "🗺️"),
    "Animation":   ("#6c3483", "#9b59b6", "✨"),
    "Children":    ("#196f3d", "#27ae60", "🌈"),
    "Comedy":      ("#7d6608", "#d4ac0d", "😂"),
    "Crime":       ("#1c2833", "#2c3e50", "🔫"),
    "Documentary": ("#2e4057", "#4a6fa5", "🎥"),
    "Drama":       ("#6e2c4a", "#c0392b", "🎭"),
    "Fantasy":     ("#1b2a4a", "#2e86c1", "🧙"),
    "Film-Noir":   ("#1a1a2e", "#16213e", "🕵️"),
    "Horror":      ("#1a001a", "#4a0040", "👻"),
    "Musical":     ("#1a0a3a", "#512e5f", "🎵"),
    "Mystery":     ("#0a2020", "#1b4f72", "🔍"),
    "Romance":     ("#922b21", "#e74c3c", "❤️"),
    "Sci-Fi":      ("#0a2744", "#1a4a7a", "🚀"),
    "Thriller":    ("#1b2631", "#2c3e50", "⚡"),
    "War":         ("#5d4037", "#795548", "🎖️"),
    "Western":     ("#5d4037", "#8d6e63", "🤠"),
}
DEFAULT_GRAD = ("#1a1a1a", "#2d2d2d", "🎬")


def get_grad(genres):
    for g in genres:
        if g in GENRE_GRAD:
            return GENRE_GRAD[g]
    return DEFAULT_GRAD


def esc(text):
    """Escape HTML special characters in text."""
    return html_module.escape(str(text))


def star_str(rating):
    full = int(rating)
    half = "&#189;" if (rating - full) >= 0.5 else ""
    return "&#9733;" * full + half


# ─────────────────── Load system (cached) ────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_system():
    from data_prep import run as prep
    prep()
    from recommender.models import Dataset
    from recommender.content_based import ContentBasedRecommender
    from recommender.collaborative import MatrixFactorizationSVD
    from recommender.pipeline import TwoStageRecommenderPipeline

    ds = Dataset(
        os.path.join(BASE_DIR, "data", "movies_clean.csv"),
        os.path.join(BASE_DIR, "data", "ratings_clean.csv"),
    )
    cb = ContentBasedRecommender(ds)
    svd = MatrixFactorizationSVD(ds, n_factors=10, n_epochs=30)
    pipe = TwoStageRecommenderPipeline(ds)
    return ds, cb, svd, pipe


@st.cache_data(show_spinner=False, ttl=86400)
def get_poster_cache():
    import json
    cache_file = os.path.join(BASE_DIR, "data", "poster_cache.json")
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_posters(movie_ids_tuple):
    try:
        from poster_cache import build_poster_cache
        return build_poster_cache(list(movie_ids_tuple))
    except Exception:
        return {}


def poster_url(movie_id, cache):
    u = cache.get(str(movie_id), "")
    return u if u else None


# ─────────────────── Card renderer ───────────────────────────────────────────
def movie_card(movie, avg_rating, img_url=None, rank=None, match=None, why=None):
    """Render a single movie poster card. All values pre-computed, HTML escaped."""
    c1, c2 = get_grad(movie.genres)[:2]
    emoji = get_grad(movie.genres)[2]

    title_safe  = esc(movie.title)
    year_safe   = esc(str(movie.year))
    stars       = star_str(avg_rating)
    rating_str  = f"{avg_rating:.1f}"

    # Rank badge
    rank_html = (
        f'<div class="rank-pin">#{rank}</div>' if rank else ""
    )

    # Match badge
    match_html = ""
    if match is not None:
        match_val = match if match > 5 else match * 20
        match_html = f'<div class="match-pin">{match_val:.0f}% Match</div>'

    # Poster image or gradient placeholder
    if img_url:
        poster_part = (
            f'<img src="{img_url}" alt="{title_safe}" '
            f'style="width:100%;aspect-ratio:2/3;object-fit:cover;display:block;" '
            f'loading="lazy"/>'
        )
    else:
        poster_part = (
            f'<div class="mcard-ph" '
            f'style="background:linear-gradient(145deg,{c1},{c2});">'
            f'{emoji}<br/><br/>{title_safe[:22]}'
            f'</div>'
        )

    # Overlay (title + year + stars) — simple fixed strings, no nested expressions
    overlay = (
        '<div class="mcard-ov">'
        f'<div class="mcard-ttl">{title_safe}</div>'
        f'<div class="mcard-sub">{year_safe} &nbsp;'
        f'<span class="mcard-stars">{stars}</span> {rating_str}</div>'
        '</div>'
    )

    # Explanation label
    why_html = ""
    if why:
        why_safe = esc(why[:65]) + ("…" if len(why) > 65 else "")
        why_html = f'<div class="why-lbl">💡 {why_safe}</div>'

    # Genre pills
    genre_pills = "".join(
        f'<span class="gpill">{esc(g)}</span>' for g in movie.genres[:3]
    )

    st.markdown(
        f'<div class="mcard">'
        f'{poster_part}'
        f'{rank_html}'
        f'{match_html}'
        f'{overlay}'
        f'{why_html}'
        f'</div>'
        f'<div style="margin-top:5px;margin-bottom:4px;">{genre_pills}</div>',
        unsafe_allow_html=True,
    )


def hero_banner(movie, avg_rating, img_url=None, label="⭐ Featured"):
    """Full-width hero banner for a featured movie."""
    c1, c2 = get_grad(movie.genres)[:2]
    title_safe = esc(movie.title)
    year_safe  = esc(str(movie.year))
    desc_safe  = esc(movie.description)
    stars      = star_str(avg_rating)
    rating_str = f"{avg_rating:.1f}"
    label_safe = esc(label)

    genre_pills = "".join(
        f'<span class="gpill">{esc(g)}</span>' for g in movie.genres[:5]
    )

    if img_url:
        bg = f"background-image:url('{img_url}');background-size:cover;background-position:center top;"
    else:
        bg = f"background:linear-gradient(135deg,{c1},{c2});"

    st.markdown(
        f'<div class="hero">'
        f'<div class="hero-bg" style="{bg}"></div>'
        f'<div class="hero-grad"></div>'
        f'<div class="hero-body">'
        f'<div class="hero-badge">{label_safe}</div>'
        f'<div class="hero-title">{title_safe}</div>'
        f'<div class="hero-year">{year_safe} &nbsp; {genre_pills}</div>'
        f'<div class="hero-desc">{desc_safe}</div>'
        f'<div class="hero-rating">{stars} <span style="color:#ccc;font-size:16px;">'
        f'{rating_str} / 5.0</span></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════ MAIN ════════════════════════════════════════════
def main():
    with st.spinner("🎬 Starting CineMatch…"):
        try:
            dataset, cb_engine, svd_engine, pipeline = load_system()
        except Exception as e:
            st.error(f"Failed to load: {e}")
            return

    poster_cache = get_poster_cache()
    n_movies = len(dataset.movies)
    n_users  = len(dataset.user_ratings)

    # ── NAV BAR ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="navbar">'
        '<div class="nav-logo">🎬 CineMatch</div>'
        '<div class="nav-item">Home</div>'
        '<div class="nav-item">Movies</div>'
        '<div class="nav-item">My List</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab_home, tab_recs, tab_similar, tab_browse = st.tabs([
        "🏠  Home", "🎯  For You", "🔍  Similar Movies", "🎞️  Browse",
    ])

    # ════════════════ HOME ═══════════════════════════════════════════════════
    with tab_home:
        # Sort movies by average rating × popularity
        all_sorted = sorted(
            dataset.movies.values(),
            key=lambda m: (
                dataset.get_average_rating(m.movie_id),
                len(dataset.movie_ratings.get(m.movie_id, {})),
            ),
            reverse=True,
        )
        top = [m for m in all_sorted
               if len(dataset.movie_ratings.get(m.movie_id, {})) >= 15][:30]

        with st.spinner("🖼️ Loading posters…"):
            new_posters = fetch_posters(tuple(m.movie_id for m in top))
            poster_cache.update(new_posters)

        # Hero — #1
        h = top[0]
        hero_banner(h, dataset.get_average_rating(h.movie_id),
                    poster_url(h.movie_id, poster_cache), "⭐ #1 Top Rated")

        # Top 10 grid
        st.markdown(
            '<div class="sec-hdr">🏆 <span class="red">Top</span> Rated Movies</div>',
            unsafe_allow_html=True,
        )
        for row_movies in [top[1:6], top[6:11]]:
            cols = st.columns(5)
            for i, m in enumerate(row_movies):
                with cols[i]:
                    movie_card(m, dataset.get_average_rating(m.movie_id),
                               poster_url(m.movie_id, poster_cache),
                               rank=top.index(m) + 1)

        # Genre rows
        featured_genres = [
            "Action", "Comedy", "Drama", "Sci-Fi",
            "Animation", "Thriller", "Crime", "Romance",
        ]
        for genre in featured_genres:
            gm = [
                m for m in all_sorted
                if genre in m.genres
                and len(dataset.movie_ratings.get(m.movie_id, {})) >= 5
            ][:6]
            if len(gm) < 3:
                continue

            new_p = fetch_posters(tuple(m.movie_id for m in gm))
            poster_cache.update(new_p)

            emoji = GENRE_GRAD.get(genre, DEFAULT_GRAD)[2]
            st.markdown(
                f'<div class="sec-hdr">{emoji} Top '
                f'<span class="red">{genre}</span> Movies</div>',
                unsafe_allow_html=True,
            )
            gcols = st.columns(6)
            for i, m in enumerate(gm):
                with gcols[i]:
                    movie_card(m, dataset.get_average_rating(m.movie_id),
                               poster_url(m.movie_id, poster_cache), rank=i + 1)

    # ════════════════ FOR YOU ════════════════════════════════════════════════
    with tab_recs:
        st.markdown(
            '<div class="sec-hdr">🎯 Personalized '
            '<span class="red">Recommendations</span></div>',
            unsafe_allow_html=True,
        )

        col_a, col_b, col_c = st.columns([1, 1, 2])
        with col_a:
            user_id = st.number_input(
                "Your User ID", min_value=1, max_value=n_users,
                value=1, step=1, help=f"Try 1 – {n_users}",
            )
        with col_b:
            top_k = st.slider("How many picks?", 5, 15, 8)
        with col_c:
            st.markdown("<br/>", unsafe_allow_html=True)
            run_btn = st.button("🚀 Get My Personalized Reel", type="primary")

        uid = int(user_id)
        user_ratings = dataset.get_user_rated_movies(uid)

        if not user_ratings:
            st.warning(f"No watch history for User {uid}. Try IDs 1–50.")
        else:
            sorted_hist = sorted(user_ratings.items(),
                                 key=lambda x: x[1], reverse=True)
            top3 = [
                esc(dataset.movies[m].title)
                for m, _ in sorted_hist[:3]
                if m in dataset.movies
            ]
            fav_genres: dict = {}
            for m_id, r in sorted_hist:
                if m_id in dataset.movies and r >= 4.0:
                    for g in dataset.movies[m_id].genres:
                        fav_genres[g] = fav_genres.get(g, 0) + 1
            top_genres = sorted(fav_genres, key=fav_genres.get, reverse=True)[:3]
            pills = "".join(
                f'<span class="gpill">{esc(g)}</span>' for g in top_genres
            )
            top3_str = " · ".join(top3)

            st.markdown(
                f'<div class="prof-box">'
                f'<strong style="color:#e50914;font-size:16px;">👤 User {uid}</strong>'
                f' &nbsp;·&nbsp; <span style="color:#ccc;">'
                f'{len(user_ratings)} movies rated</span><br/>'
                f'<span style="color:#888;font-size:13px;">'
                f'Recently watched: {top3_str}</span><br/>'
                f'<span style="color:#888;font-size:12px;">Favourite genres: </span>'
                f'{pills}'
                f'</div>',
                unsafe_allow_html=True,
            )

            with st.spinner("🤖 Running 3-stage AI pipeline…"):
                recs = pipeline.recommend(user_id=uid, top_k=top_k)

            if not recs:
                st.warning("Not enough data to generate recommendations.")
            else:
                rec_ids = tuple(r.movie.movie_id for r in recs)
                new_p = fetch_posters(rec_ids)
                poster_cache.update(new_p)

                r0 = recs[0]
                hero_banner(
                    r0.movie,
                    dataset.get_average_rating(r0.movie.movie_id),
                    poster_url(r0.movie.movie_id, poster_cache),
                    label=f"🎯 #1 Pick for You · {r0.score:.0f}% Match",
                )

                st.markdown(
                    f'<div class="sec-hdr">Your Top '
                    f'<span class="red">{len(recs)}</span> Picks</div>',
                    unsafe_allow_html=True,
                )

                per_row = 4
                for start in range(1, len(recs), per_row):
                    row = recs[start: start + per_row]
                    rcols = st.columns(per_row)
                    for i, r in enumerate(row):
                        with rcols[i]:
                            avg = dataset.get_average_rating(r.movie.movie_id)
                            movie_card(
                                r.movie, avg,
                                poster_url(r.movie.movie_id, poster_cache),
                                rank=start + i + 1,
                                match=r.score,
                                why=r.explanation,
                            )

            # Watch history expander
            with st.expander(f"📖 Full Watch History ({len(user_ratings)} movies)"):
                sorted_all = sorted(user_ratings.items(),
                                    key=lambda x: x[1], reverse=True)
                hist_ids = tuple(
                    m for m, _ in sorted_all[:20] if m in dataset.movies
                )
                new_p = fetch_posters(hist_ids)
                poster_cache.update(new_p)

                h_cols = st.columns(5)
                for idx, (m_id, rating) in enumerate(sorted_all[:20]):
                    if m_id in dataset.movies:
                        with h_cols[idx % 5]:
                            movie_card(
                                dataset.movies[m_id], rating,
                                poster_url(m_id, poster_cache),
                            )

    # ════════════════ SIMILAR MOVIES ════════════════════════════════════════
    with tab_similar:
        st.markdown(
            '<div class="sec-hdr">🔍 Find '
            '<span class="red">Similar</span> Movies</div>',
            unsafe_allow_html=True,
        )

        all_titles = sorted(
            (m.title for m in dataset.movies.values())
        )

        sc1, sc2 = st.columns([3, 1])
        with sc1:
            query = st.text_input(
                "🔎 Type a movie title",
                placeholder="e.g. The Matrix, Toy Story, Inception…",
            )
        with sc2:
            sim_n = st.slider("Results", 5, 15, 8)

        if query:
            ql = query.lower()
            matches = [t for t in all_titles if ql in t.lower()][:10]
            if matches:
                selected = st.selectbox("Select:", matches)
                movie = dataset.find_movie_by_title(selected)
                if movie:
                    avg_sel = dataset.get_average_rating(movie.movie_id)
                    new_p = fetch_posters((movie.movie_id,))
                    poster_cache.update(new_p)
                    hero_banner(movie, avg_sel,
                                poster_url(movie.movie_id, poster_cache),
                                "🎬 Selected Movie")

                    with st.spinner("🔎 Finding similar movies…"):
                        similar = cb_engine.recommend_similar_movies(
                            movie.movie_id, top_n=sim_n
                        )

                    if similar:
                        sim_ids = tuple(r.movie.movie_id for r in similar)
                        new_p = fetch_posters(sim_ids)
                        poster_cache.update(new_p)

                        st.markdown(
                            f'<div class="sec-hdr">Movies Like '
                            f'<span class="red">{esc(movie.title)}</span></div>',
                            unsafe_allow_html=True,
                        )
                        per_row = 4
                        for start in range(0, len(similar), per_row):
                            row = similar[start: start + per_row]
                            rcols = st.columns(per_row)
                            for i, r in enumerate(row):
                                with rcols[i]:
                                    avg = dataset.get_average_rating(
                                        r.movie.movie_id
                                    )
                                    movie_card(
                                        r.movie, avg,
                                        poster_url(r.movie.movie_id, poster_cache),
                                        rank=start + i + 1,
                                        match=r.score * 100,
                                        why=r.explanation,
                                    )
            else:
                st.info("No movies found. Try a different title.")
        else:
            st.markdown("#### 🎬 Popular starting points:")
            suggestions = [
                "Toy Story", "The Matrix", "Pulp Fiction",
                "Forrest Gump", "Jurassic Park", "The Dark Knight",
                "Schindler's List", "Goodfellas", "Inception",
            ]
            sc = st.columns(5)
            for i, s in enumerate(suggestions):
                m = dataset.find_movie_by_title(s)
                if m:
                    avg = dataset.get_average_rating(m.movie_id)
                    with sc[i % 5]:
                        st.markdown(
                            f'<div class="scard" style="padding:14px;cursor:pointer;">'
                            f'<div style="font-size:13px;font-weight:700;color:#fff;">'
                            f'{esc(m.title)}</div>'
                            f'<div style="font-size:11px;color:#f5c518;">'
                            f'{star_str(avg)} {avg:.1f}</div>'
                            f'<div style="font-size:10px;color:#888;">{m.year}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

    # ════════════════ BROWSE ════════════════════════════════════════════════
    with tab_browse:
        st.markdown(
            '<div class="sec-hdr">🎞️ Browse by '
            '<span class="red">Genre</span></div>',
            unsafe_allow_html=True,
        )

        all_genres = dataset.get_all_genres()
        b1, b2, b3 = st.columns([2, 1, 1])
        with b1:
            idx0 = all_genres.index("Action") if "Action" in all_genres else 0
            sel_genre = st.selectbox("Pick a genre", all_genres, index=idx0)
        with b2:
            sort_opt = st.selectbox("Sort by",
                                    ["⭐ Rating", "📅 Newest", "🔤 A–Z"])
        with b3:
            show_n = st.select_slider("Show", options=[12, 20, 30, 40], value=20)

        gm_all = [
            m for m in dataset.movies.values() if sel_genre in m.genres
        ]
        if sort_opt == "⭐ Rating":
            gm_all.sort(
                key=lambda m: dataset.get_average_rating(m.movie_id),
                reverse=True,
            )
        elif sort_opt == "📅 Newest":
            gm_all.sort(key=lambda m: m.year, reverse=True)
        else:
            gm_all.sort(key=lambda m: m.title)

        display = gm_all[:show_n]
        new_p = fetch_posters(tuple(m.movie_id for m in display))
        poster_cache.update(new_p)

        if display:
            hero_banner(
                display[0],
                dataset.get_average_rating(display[0].movie_id),
                poster_url(display[0].movie_id, poster_cache),
                label=f"🏆 Best {sel_genre}",
            )

        st.markdown(
            f'<div style="color:#888;font-size:13px;margin-bottom:16px;">'
            f'{len(gm_all)} {sel_genre} movies · showing {len(display)}'
            f'</div>',
            unsafe_allow_html=True,
        )

        per_row = 4
        for start in range(1, len(display), per_row):
            row = display[start: start + per_row]
            rcols = st.columns(per_row)
            for i, m in enumerate(row):
                with rcols[i]:
                    avg = dataset.get_average_rating(m.movie_id)
                    n_r = len(dataset.movie_ratings.get(m.movie_id, {}))
                    movie_card(m, avg,
                               poster_url(m.movie_id, poster_cache),
                               rank=start + i + 1)
                    st.caption(f"{n_r} ratings")


if __name__ == "__main__":
    main()
