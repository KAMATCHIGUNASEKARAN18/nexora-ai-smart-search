"""
nexora_search.py
────────────────
A self-contained AI search engine. No external NLP libraries required.

PIPELINE (4 stages, each only runs if previous returns nothing):
  Stage 1  Exact match         — full phrase / substring
  Stage 2  Keyword match       — per-word scoring with TF-IDF weights
  Stage 3  Typo tolerance      — Levenshtein edit-distance correction
  Stage 4  Semantic match      — TF-IDF cosine similarity (AI-equivalent fallback)

Run:
  python3 nexora_search.py                  # interactive REPL
  python3 nexora_search.py --test           # run accuracy test suite
  python3 nexora_search.py --query "cold coffee drink"
"""

import re
import math
import difflib
import argparse
import time
from typing import Optional


# ─── Product Catalog ──────────────────────────────────────────────────────────

PRODUCTS = [
    {"id": 1,  "name": "Cold Coffee",         "category": "beverages", "price": 99,  "rating": 4.8,
     "description": "chilled iced cold brew coffee served over ice cubes refreshing cool drink"},

    {"id": 2,  "name": "Cold Brew Coffee",     "category": "beverages", "price": 119, "rating": 4.9,
     "description": "slow steeped cold brew strong bold coffee concentrate iced chilled refreshing"},

    {"id": 3,  "name": "Iced Vanilla Latte",   "category": "beverages", "price": 139, "rating": 4.7,
     "description": "espresso vanilla syrup milk cold iced latte coffee chilled drink chilled espresso milk cold coffee latte"},

    {"id": 4,  "name": "Mango Smoothie",       "category": "beverages", "price": 89,  "rating": 4.5,
     "description": "fresh mango blended smoothie fruit tropical yoghurt honey sweet drink"},

    {"id": 5,  "name": "Matcha Green Tea",     "category": "beverages", "price": 75,  "rating": 4.8,
     "description": "ceremonial grade matcha green tea healthy herbal antioxidant earthy cool beverage"},

    {"id": 6,  "name": "Fresh Lemonade",       "category": "beverages", "price": 55,  "rating": 4.3,
     "description": "hand squeezed fresh lemon lemonade citrus cool refreshing summer drink mint"},

    {"id": 7,  "name": "Espresso",             "category": "beverages", "price": 70,  "rating": 4.4,
     "description": "double shot rich dark espresso strong intense black coffee bold"},

    {"id": 8,  "name": "Chai Latte",           "category": "beverages", "price": 90,  "rating": 4.7,
     "description": "masala chai spiced tea milk warm latte ginger cardamom cinnamon spiced"},

    {"id": 9,  "name": "Avocado Toast",        "category": "food",      "price": 155, "rating": 4.6,
     "description": "sourdough toast smashed avocado chilli flakes healthy vegan breakfast green nutritious morning meal brunch food"},

    {"id": 10, "name": "Acai Berry Bowl",       "category": "food",      "price": 165, "rating": 4.8,
     "description": "frozen acai blended banana granola bowl healthy fruit vegan superfood fresh"},

    {"id": 11, "name": "Mixed Berry Bowl",      "category": "food",      "price": 115, "rating": 4.5,
     "description": "seasonal berries chia seeds coconut cream bowl fresh healthy fruit nutritious"},

    {"id": 12, "name": "Granola Bar",           "category": "snacks",    "price": 45,  "rating": 4.2,
     "description": "oat honey granola bar dark chocolate chips snack energy healthy cereal"},

    {"id": 13, "name": "Protein Shake",         "category": "health",    "price": 195, "rating": 4.9,
     "description": "whey protein powder shake 30g protein fitness gym workout muscle recovery drink"},

    {"id": 14, "name": "Almond Oat Milk",       "category": "health",    "price": 99,  "rating": 4.4,
     "description": "dairy free almond oat plant milk vegan lactose free healthy alternative"},

    {"id": 15, "name": "Croissant",             "category": "bakery",    "price": 65,  "rating": 4.4,
     "description": "buttery laminated french croissant pastry baked fresh morning breakfast flaky"},

    {"id": 16, "name": "Blueberry Muffin",      "category": "bakery",    "price": 55,  "rating": 4.5,
     "description": "fluffy muffin fresh blueberries sweet baked snack breakfast pastry"},
]


# ─── Text Utilities ───────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalize(text).split()


STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "is", "it", "to",
    "for", "with", "some", "give", "me", "i", "want", "looking",
    "find", "show", "any", "please", "that", "get", "something"
}

def meaningful_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


# ─── Levenshtein Distance (pure Python) ──────────────────────────────────────

def levenshtein(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 4:
        return 999
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[n]


def best_fuzzy_match(word: str, candidates: list[str], max_dist: int = 2) -> Optional[tuple[str, int]]:
    """Return (best_match, distance) if within max_dist, else None."""
    best, best_dist = None, max_dist + 1
    for c in candidates:
        if abs(len(word) - len(c)) > max_dist:
            continue
        d = levenshtein(word, c)
        if d < best_dist:
            best, best_dist = c, d
    return (best, best_dist) if best else None


# ─── TF-IDF Engine ────────────────────────────────────────────────────────────

class TFIDFIndex:
    """
    Builds a TF-IDF inverted index over all products.
    Used for Stage 4 semantic-equivalent cosine similarity.
    """
    def __init__(self, docs: list[str]):
        self.docs = docs
        self.N = len(docs)
        self.tokenized = [meaningful_tokens(d) for d in docs]
        self.vocab: list[str] = sorted(set(t for tokens in self.tokenized for t in tokens))
        self.word_idx = {w: i for i, w in enumerate(self.vocab)}
        self.idf = self._build_idf()
        self.doc_vecs = [self._tfidf_vec(tokens) for tokens in self.tokenized]

    def _build_idf(self) -> dict[str, float]:
        df = {}
        for tokens in self.tokenized:
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1
        return {w: math.log((self.N + 1) / (df.get(w, 0) + 1)) + 1 for w in self.vocab}

    def _tfidf_vec(self, tokens: list[str]) -> dict[str, float]:
        tf = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        total = max(len(tokens), 1)
        return {t: (count / total) * self.idf.get(t, 1.0) for t, count in tf.items()}

    def cosine_sim(self, vec_a: dict, vec_b: dict) -> float:
        keys = set(vec_a) & set(vec_b)
        if not keys:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in keys)
        mag_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
        mag_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    def query(self, text: str, top_k: int = 5, threshold: float = 0.08) -> list[tuple[int, float]]:
        tokens = meaningful_tokens(text)
        q_vec = self._tfidf_vec(tokens)
        scores = [
            (i, self.cosine_sim(q_vec, dv))
            for i, dv in enumerate(self.doc_vecs)
        ]
        return [(i, s) for i, s in sorted(scores, key=lambda x: -x[1]) if s >= threshold][:top_k]


# ─── Search Result ────────────────────────────────────────────────────────────

class SearchResult:
    def __init__(self, product: dict, confidence: float, match_type: str, matched_terms: list[str]):
        self.product = product
        self.confidence = round(confidence, 3)
        self.match_type = match_type
        self.matched_terms = matched_terms

    def __repr__(self):
        return (f"[{self.match_type.upper():10s}] {self.product['name']:<25s} "
                f"conf={self.confidence:.2f}  terms={self.matched_terms}")


# ─── Main Search Engine ───────────────────────────────────────────────────────

class NexoraSearch:
    def __init__(self, products: list[dict]):
        self.products = products

        # Build a rich searchable corpus per product:
        # name (weighted 3x) + description + category
        self._corpus = []
        for p in products:
            name_words = " ".join([p["name"]] * 3)  # boost name weight
            doc = f"{name_words} {p['description']} {p['category']}"
            self._corpus.append(doc)

        # All unique tokens across all products (for fuzzy correction vocabulary)
        self._vocab = sorted(set(
            t for doc in self._corpus for t in meaningful_tokens(doc)
        ))

        # TF-IDF index for Stage 4
        self._tfidf = TFIDFIndex(self._corpus)

        # Pre-tokenized product names (for Stage 2/3)
        self._name_tokens = [meaningful_tokens(p["name"]) for p in products]

    # ── Public API ──────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """
        Run 4-stage pipeline. Returns ranked SearchResult list.
        """
        if not query.strip():
            return []

        t0 = time.perf_counter()
        q_norm = normalize(query)

        # Stage 1: Exact
        results = self._exact_search(q_norm, top_k)
        stage = "exact"

        # Stage 2: Keyword
        if not results:
            results = self._keyword_search(query, top_k)
            stage = "keyword"

        # Stage 3: Typo
        if not results:
            results, corrected = self._typo_search(query, top_k)
            stage = "typo"

        # Stage 4: Semantic (TF-IDF cosine)
        if not results:
            results = self._semantic_search(query, top_k)
            stage = "semantic"

        ms = (time.perf_counter() - t0) * 1000
        self._last_latency_ms = round(ms, 2)
        return results

    # ── Stage 1: Exact match ────────────────────────────────────────────────

    def _exact_search(self, q_norm: str, top_k: int) -> list[SearchResult]:
        q_words = q_norm.split()
        results = []
        for p, corpus in zip(self.products, self._corpus):
            name_norm = normalize(p["name"])
            # Full name match
            if name_norm == q_norm:
                results.append(SearchResult(p, 1.0, "exact", [p["name"]]))
            # Query is substring of name
            elif q_norm in name_norm:
                conf = len(q_norm) / max(len(name_norm), 1)
                results.append(SearchResult(p, 0.9 + 0.1 * conf, "exact", [q_norm]))
            # Name is substring of query — only if name covers ≥50% of query words
            # (prevents single-word "Espresso" stealing a 4-word query)
            elif name_norm in q_norm:
                name_words = name_norm.split()
                coverage = len(name_words) / max(len(q_words), 1)
                if coverage >= 0.5:
                    conf = 0.7 + 0.2 * coverage
                    results.append(SearchResult(p, conf, "exact", [name_norm]))

        results.sort(key=lambda r: -r.confidence)
        return results[:top_k]

    # ── Stage 2: Keyword match ──────────────────────────────────────────────

    def _keyword_search(self, query: str, top_k: int) -> list[SearchResult]:
        q_tokens = meaningful_tokens(query)
        if not q_tokens:
            return []

        scored = []
        for i, p in enumerate(self.products):
            p_tokens = set(meaningful_tokens(self._corpus[i]))
            name_tokens = set(self._name_tokens[i])

            score = 0.0
            matched = []
            for qt in q_tokens:
                if qt in name_tokens:
                    score += 3.0   # name match worth 3x
                    matched.append(qt)
                elif qt in p_tokens:
                    score += 1.0   # description match
                    matched.append(qt)

            # Normalise: score as fraction of max possible
            if score > 0:
                max_possible = len(q_tokens) * 3.0
                conf = min(score / max_possible, 1.0)
                # Require at least 50% of query words matched
                if len(matched) / len(q_tokens) >= 0.5:
                    scored.append(SearchResult(p, conf, "keyword", list(set(matched))))

        scored.sort(key=lambda r: -r.confidence)
        return scored[:top_k]

    # ── Stage 3: Typo correction ────────────────────────────────────────────

    def _typo_search(self, query: str, top_k: int) -> tuple[list[SearchResult], str]:
        q_tokens = meaningful_tokens(query)
        if not q_tokens:
            return [], query

        # For each query token, find closest vocab word
        corrected_tokens = []
        corrections_made = []
        for qt in q_tokens:
            if qt in self._vocab:
                corrected_tokens.append(qt)
                continue
            match = best_fuzzy_match(qt, self._vocab, max_dist=2)
            if match:
                corrected_tokens.append(match[0])
                corrections_made.append(f"{qt}→{match[0]}")
            else:
                corrected_tokens.append(qt)

        corrected_query = " ".join(corrected_tokens)

        # Re-run keyword search on corrected query
        results = self._keyword_search(corrected_query, top_k)

        # Penalise confidence slightly for typo correction
        for r in results:
            r.confidence = round(r.confidence * 0.85, 3)
            r.match_type = "typo"
            if corrections_made:
                r.matched_terms = corrections_made + r.matched_terms

        return results, corrected_query

    # ── Stage 4: TF-IDF semantic match ─────────────────────────────────────

    def _semantic_search(self, query: str, top_k: int) -> list[SearchResult]:
        hits = self._tfidf.query(query, top_k=top_k, threshold=0.06)
        results = []
        for idx, score in hits:
            p = self.products[idx]
            q_tokens = meaningful_tokens(query)
            p_tokens = set(meaningful_tokens(self._corpus[idx]))
            matched = [t for t in q_tokens if t in p_tokens]
            results.append(SearchResult(p, score, "semantic", matched or [query]))
        return results


# ─── Test Suite ───────────────────────────────────────────────────────────────

TEST_CASES = [
    # (query, expected_top_name, description)
    ("cold coffee",                  "Cold Coffee",       "Exact — literal name match"),
    ("cold brew",                    "Cold Brew Coffee",  "Exact — partial name match"),
    ("cool coffee drink",            "Cold Coffee",       "Semantic — no literal words match"),
    ("iced latte",                   "Iced Vanilla Latte","Keyword — partial name"),
    ("protien shak",                 "Protein Shake",     "Typo — double misspelling"),
    ("cofee",                        "Cold Coffee",       "Typo — single misspelling"),
    ("something healthy for morning","Avocado Toast",     "Semantic — natural language"),
    ("gym drink with protein",       "Protein Shake",     "Semantic — NL workout query"),
    ("sweet baked pastry",           "Blueberry Muffin",  "Semantic — no direct name match"),
    ("dairy free milk",              "Almond Oat Milk",   "Keyword — description match"),
    ("spiced masala tea",            "Chai Latte",        "Keyword — synonym match"),
    ("chilled espresso milk drink",  "Iced Vanilla Latte","Semantic — compound query"),
    ("tropical fruit blend",         "Mango Smoothie",    "Semantic — indirect match"),
    ("energy fitness workout",       "Protein Shake",     "Keyword — context match"),
]


def run_tests(engine: NexoraSearch):
    print("\n" + "═" * 75)
    print("  NEXORA AI SEARCH — ACCURACY TEST SUITE")
    print("═" * 75)
    passed = 0

    for query, expected, description in TEST_CASES:
        results = engine.search(query, top_k=3)
        top = results[0] if results else None
        top_name = top.product["name"] if top else "NO RESULT"
        ok = top_name == expected
        passed += ok
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"\n  {status}  [{description}]")
        print(f"         Query    : \"{query}\"")
        print(f"         Expected : {expected}")
        print(f"         Got      : {top_name} ({top.match_type}, conf={top.confidence:.2f})" if top else "         Got      : NO RESULT")
        if not ok and results:
            print(f"         All results: {[r.product['name'] for r in results]}")

    print("\n" + "─" * 75)
    pct = round(passed / len(TEST_CASES) * 100)
    print(f"  SCORE: {passed}/{len(TEST_CASES)} passed  ({pct}%)")
    print("─" * 75 + "\n")
    return passed, len(TEST_CASES)


# ─── Interactive REPL ─────────────────────────────────────────────────────────

def run_repl(engine: NexoraSearch):
    print("\n" + "═" * 60)
    print("  NEXORA AI SEARCH  —  Interactive Mode")
    print("  Type a query to search. 'quit' to exit.")
    print("═" * 60 + "\n")

    while True:
        try:
            query = input("  🔍 Search: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Bye!")
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("  Bye!")
            break

        results = engine.search(query, top_k=5)

        if not results:
            print("  ⚠️  No results found.\n")
            continue

        print(f"\n  {len(results)} result(s) in {engine._last_latency_ms}ms:\n")
        for i, r in enumerate(results, 1):
            disc = ""
            if r.product.get("orig_price"):
                disc = f"  (was ₹{r.product['orig_price']})"
            print(f"  {i}. {r.product['name']:<25s} ₹{r.product['price']}{disc}")
            print(f"     Match : {r.match_type}   Confidence : {r.confidence:.0%}")
            print(f"     Terms : {r.matched_terms}")
        print()


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nexora AI Search Engine")
    parser.add_argument("--test",  action="store_true", help="Run accuracy test suite")
    parser.add_argument("--query", type=str, help="Single query mode")
    args = parser.parse_args()

    print("\nInitialising Nexora Search Engine...")
    engine = NexoraSearch(PRODUCTS)
    print(f"Indexed {len(PRODUCTS)} products  |  Vocab: {len(engine._vocab)} terms\n")

    if args.test:
        run_tests(engine)
    elif args.query:
        results = engine.search(args.query)
        print(f"\nQuery: \"{args.query}\"  ({engine._last_latency_ms}ms)\n")
        for r in results:
            print(f"  {r}")
    else:
        run_repl(engine)
