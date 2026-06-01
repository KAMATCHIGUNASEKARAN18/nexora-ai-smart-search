"""
nexora_server.py
────────────────
Full backend for Nexora AI Search.

  Database  : SQLite (built-in, zero setup)
  API       : FastAPI  (pip install fastapi uvicorn)
  Search    : nexora_search.py (must be in same folder)
  Real-time : WebSocket at ws://localhost:8000/ws/search

Run:
  pip install fastapi uvicorn
  py nexora_server.py

Then open:
  http://localhost:8000          → API info
  http://localhost:8000/docs     → Swagger UI (interactive docs)
  http://localhost:8000/search?q=cold+coffee
  http://localhost:8000/suggest?q=col
  http://localhost:8000/history
  http://localhost:8000/trending
"""

import sqlite3
import json
import time
import asyncio
from datetime import datetime
from contextlib import asynccontextmanager

try:
    from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse
except ImportError:
    print("\n❌  FastAPI not found. Install it first:\n")
    print("    pip install fastapi uvicorn\n")
    raise SystemExit(1)

# Import our search engine
try:
    from nexora_search_1 import NexoraSearch, PRODUCTS
except ImportError:
    print("\n❌  nexora_search.py not found.")
    print("    Make sure nexora_search.py is in the same folder as this file.\n")
    raise SystemExit(1)


# ─── Database Setup (SQLite) ───────────────────────────────────────────────────

DB_FILE = "nexora.db"


def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row   # lets us access columns by name
    return conn


def init_db():
    """Create tables and seed products on first run."""
    conn = get_db()
    cur = conn.cursor()

    # Products table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id          INTEGER PRIMARY KEY,
            name        TEXT NOT NULL,
            description TEXT,
            price       REAL NOT NULL,
            orig_price  REAL,
            category    TEXT,
            emoji       TEXT,
            rating      REAL DEFAULT 0,
            review_count INTEGER DEFAULT 0
        )
    """)

    # Search history / logs table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS search_logs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            query        TEXT NOT NULL,
            match_type   TEXT,
            result_count INTEGER DEFAULT 0,
            top_result   TEXT,
            confidence   REAL,
            response_ms  REAL,
            searched_at  TEXT DEFAULT (datetime('now'))
        )
    """)

    # Trending table — counts per query
    cur.execute("""
        CREATE TABLE IF NOT EXISTS trending (
            query TEXT PRIMARY KEY,
            count INTEGER DEFAULT 1,
            last_searched TEXT DEFAULT (datetime('now'))
        )
    """)

    # Seed products if empty
    cur.execute("SELECT COUNT(*) FROM products")
    if cur.fetchone()[0] == 0:
        EMOJIS = {
            "Cold Coffee": "☕", "Cold Brew Coffee": "☕", "Iced Vanilla Latte": "🥤",
            "Mango Smoothie": "🥭", "Matcha Green Tea": "🍵", "Fresh Lemonade": "🍋",
            "Espresso": "☕", "Chai Latte": "🫖", "Avocado Toast": "🥑",
            "Acai Berry Bowl": "🍇", "Mixed Berry Bowl": "🍓", "Granola Bar": "🍫",
            "Protein Shake": "💪", "Almond Oat Milk": "🥛",
            "Croissant": "🥐", "Blueberry Muffin": "🫐",
        }
        ORIG = {
            "Cold Brew Coffee": 149, "Iced Vanilla Latte": 169, "Fresh Lemonade": 65,
            "Avocado Toast": 180, "Protein Shake": 240, "Chai Latte": 105,
        }
        for p in PRODUCTS:
            cur.execute("""
                INSERT INTO products (id, name, description, price, orig_price, category, emoji, rating, review_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                p["id"], p["name"], p["description"], p["price"],
                ORIG.get(p["name"]), p["category"],
                EMOJIS.get(p["name"], "🛍️"), p["rating"],
                int(p["rating"] * 60),
            ))
        print(f"[DB] Seeded {len(PRODUCTS)} products into {DB_FILE}")

    conn.commit()
    conn.close()
    print(f"[DB] SQLite ready → {DB_FILE}")


# ─── Log search to DB ─────────────────────────────────────────────────────────

def log_search(query: str, match_type: str, result_count: int,
               top_result: str, confidence: float, response_ms: float):
    try:
        conn = get_db()
        cur = conn.cursor()

        # Insert log
        cur.execute("""
            INSERT INTO search_logs (query, match_type, result_count, top_result, confidence, response_ms)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (query.lower().strip(), match_type, result_count, top_result,
              round(confidence, 3), round(response_ms, 2)))

        # Upsert trending count
        cur.execute("""
            INSERT INTO trending (query, count, last_searched)
            VALUES (?, 1, datetime('now'))
            ON CONFLICT(query) DO UPDATE SET
                count = count + 1,
                last_searched = datetime('now')
        """, (query.lower().strip(),))

        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB] log error: {e}")


# ─── App Startup ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    print("[Search] Initialising search engine...")
    app.state.engine = NexoraSearch(PRODUCTS)
    print(f"[Search] Ready — {len(PRODUCTS)} products indexed, vocab={len(app.state.engine._vocab)} terms")
    yield
    print("[Shutdown] Done.")


app = FastAPI(
    title="Nexora AI Search API",
    description="""
## AI Smart Search Backend

4-stage search pipeline:
1. **Exact match** — full phrase / substring
2. **Keyword match** — TF-IDF weighted word scoring
3. **Typo correction** — Levenshtein edit-distance
4. **Semantic match** — cosine similarity fallback

Real-time search via **WebSocket** at `ws://localhost:8000/ws/search`
    """,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow frontend on any port
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── REST: Search ──────────────────────────────────────────────────────────────

@app.get("/search", summary="Search products", tags=["Search"])
async def search(
    q: str = Query(..., min_length=1, description="Search query"),
    category: str = Query(None, description="Filter by category"),
    max_price: float = Query(None, description="Max price filter"),
    limit: int = Query(5, ge=1, le=20),
):
    """
    Main search endpoint. Returns ranked results with match_type and confidence.

    Try: `/search?q=cool+coffee+drink` or `/search?q=protien+shak`
    """
    t0 = time.perf_counter()
    engine: NexoraSearch = app.state.engine

    results = engine.search(q, top_k=20)

    # Apply filters
    if category:
        results = [r for r in results if r.product["category"] == category]
    if max_price:
        results = [r for r in results if r.product["price"] <= max_price]

    results = results[:limit]
    elapsed = (time.perf_counter() - t0) * 1000

    # Fetch full product data from DB
    conn = get_db()
    cur = conn.cursor()
    output = []
    for r in results:
        cur.execute("SELECT * FROM products WHERE id = ?", (r.product["id"],))
        row = cur.fetchone()
        if row:
            output.append({
                "id":           row["id"],
                "name":         row["name"],
                "price":        row["price"],
                "orig_price":   row["orig_price"],
                "category":     row["category"],
                "emoji":        row["emoji"],
                "rating":       row["rating"],
                "review_count": row["review_count"],
                "match_type":   r.match_type,
                "confidence":   r.confidence,
                "matched_terms": r.matched_terms,
            })
    conn.close()

    top = results[0] if results else None

    # Log to DB (non-blocking)
    asyncio.get_event_loop().run_in_executor(None, log_search,
        q,
        top.match_type if top else "none",
        len(output),
        top.product["name"] if top else "",
        top.confidence if top else 0.0,
        elapsed,
    )

    return {
        "meta": {
            "query":        q,
            "result_count": len(output),
            "match_type":   top.match_type if top else "none",
            "confidence":   top.confidence if top else 0.0,
            "response_ms":  round(elapsed, 2),
        },
        "results": output,
    }


# ─── REST: Suggest (autocomplete) ─────────────────────────────────────────────

@app.get("/suggest", summary="Autocomplete suggestions", tags=["Search"])
async def suggest(q: str = Query(..., min_length=1)):
    """
    Fast autocomplete — blends product name matches + recent search history.
    Designed for keystroke-level latency (< 5ms).
    """
    engine: NexoraSearch = app.state.engine
    results = engine.search(q, top_k=5)

    # Product suggestions
    suggestions = [
        {
            "text":       r.product["name"],
            "type":       "product",
            "emoji":      next((p["name"] for p in PRODUCTS if p["name"] == r.product["name"]), ""),
            "price":      r.product["price"],
            "match_type": r.match_type,
            "confidence": r.confidence,
        }
        for r in results
    ]

    # Blend in recent search history
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT query FROM search_logs
        WHERE query LIKE ?
        ORDER BY searched_at DESC
        LIMIT 3
    """, (f"{q.lower()}%",))
    for row in cur.fetchall():
        if not any(s["text"].lower() == row["query"] for s in suggestions):
            suggestions.append({"text": row["query"], "type": "history"})
    conn.close()

    return {"suggestions": suggestions[:8]}


# ─── REST: Search History ──────────────────────────────────────────────────────

@app.get("/history", summary="Recent search history", tags=["Analytics"])
async def history(limit: int = Query(20, le=50)):
    """Returns the last N searches logged in the database."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT query, match_type, result_count, top_result, confidence, response_ms, searched_at
        FROM search_logs
        ORDER BY searched_at DESC
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {"history": rows, "count": len(rows)}


# ─── REST: Trending ────────────────────────────────────────────────────────────

@app.get("/trending", summary="Trending searches", tags=["Analytics"])
async def trending(limit: int = Query(10, le=20)):
    """Returns top searched queries ranked by frequency."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT query, count, last_searched
        FROM trending
        ORDER BY count DESC
        LIMIT ?
    """, (limit,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {"trending": rows}


# ─── REST: Products ────────────────────────────────────────────────────────────

@app.get("/products", summary="List all products", tags=["Products"])
async def products(category: str = Query(None)):
    """Returns all products, optionally filtered by category."""
    conn = get_db()
    cur = conn.cursor()
    if category:
        cur.execute("SELECT * FROM products WHERE category = ?", (category,))
    else:
        cur.execute("SELECT * FROM products ORDER BY category, name")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {"products": rows, "count": len(rows)}


# ─── WebSocket: Real-time Search ──────────────────────────────────────────────

@app.websocket("/ws/search")
async def ws_search(websocket: WebSocket):
    """
    Real-time search over WebSocket.

    Client sends:  {"query": "cold coffee"}
    Server pushes: {"type": "results", "data": {...}, "latency_ms": 0.3}

    Connect with: ws://localhost:8000/ws/search
    """
    await websocket.accept()
    engine: NexoraSearch = app.state.engine
    print(f"[WS] Client connected")

    try:
        while True:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=60.0)
            msg = json.loads(raw)
            query = msg.get("query", "").strip()

            if not query:
                await websocket.send_json({"type": "empty"})
                continue

            t0 = time.perf_counter()
            results = engine.search(query, top_k=5)
            elapsed = round((time.perf_counter() - t0) * 1000, 2)

            output = [
                {
                    "name":         r.product["name"],
                    "price":        r.product["price"],
                    "category":     r.product["category"],
                    "match_type":   r.match_type,
                    "confidence":   r.confidence,
                    "matched_terms": r.matched_terms,
                }
                for r in results
            ]

            await websocket.send_json({
                "type":       "results",
                "query":      query,
                "results":    output,
                "count":      len(output),
                "latency_ms": elapsed,
            })

    except asyncio.TimeoutError:
        await websocket.close(code=1001)
    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except:
            pass


# ─── Home page ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home():
    return """
    <html><head><title>Nexora AI Search</title>
    <style>
        body{font-family:system-ui,sans-serif;max-width:700px;margin:60px auto;padding:20px;color:#1a1a2e}
        h1{font-size:28px;margin-bottom:4px}span.ai{color:#534AB7}
        p{color:#666;margin-bottom:30px}
        .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
        a.card{display:block;padding:16px 20px;border:1px solid #e0e0e0;border-radius:12px;
               text-decoration:none;color:#1a1a2e;transition:border-color .15s}
        a.card:hover{border-color:#534AB7}
        a.card b{display:block;margin-bottom:4px}
        a.card span{font-size:13px;color:#888;font-family:monospace}
        .ws{background:#EEEDFE;border-color:#AFA9EC!important}
    </style></head>
    <body>
        <h1>Nexora <span class="ai">AI</span> Search API</h1>
        <p>4-stage search engine: exact → keyword → typo → semantic</p>
        <div class="grid">
            <a class="card" href="/search?q=cold+coffee">
                <b>🔍 Search</b><span>GET /search?q=cold+coffee</span>
            </a>
            <a class="card" href="/suggest?q=col">
                <b>💡 Suggest</b><span>GET /suggest?q=col</span>
            </a>
            <a class="card" href="/history">
                <b>🕓 History</b><span>GET /history</span>
            </a>
            <a class="card" href="/trending">
                <b>🔥 Trending</b><span>GET /trending</span>
            </a>
            <a class="card" href="/products">
                <b>📦 Products</b><span>GET /products</span>
            </a>
            <a class="card" href="/docs">
                <b>📖 Swagger Docs</b><span>GET /docs</span>
            </a>
            <a class="card ws" href="/docs#/default/ws_search_ws_search_get">
                <b>⚡ WebSocket</b><span>ws://localhost:8000/ws/search</span>
            </a>
        </div>
    </body></html>
    """


# ─── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        import uvicorn
    except ImportError:
        print("\n❌  uvicorn not found. Install it:\n")
        print("    pip install fastapi uvicorn\n")
        raise SystemExit(1)

    print("\n" + "═" * 55)
    print("  NEXORA AI SEARCH SERVER")
    print("═" * 55)
    print("  http://localhost:8000          → Home")
    print("  http://localhost:8000/docs     → Swagger UI")
    print("  http://localhost:8000/search?q=cold+coffee")
    print("  ws://localhost:8000/ws/search  → WebSocket")
    print("═" * 55 + "\n")

    uvicorn.run("nexora_server:app", host="0.0.0.0", port=8000, reload=True)
