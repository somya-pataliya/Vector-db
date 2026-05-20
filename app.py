from flask import Flask, request, jsonify
import math
import random
import time
import threading
import heapq
from collections import defaultdict
import requests

app = Flask(__name__)

DIMS = 16


# ============================================================
# DATA TYPES
# ============================================================

class VectorItem:
    def __init__(self, id_, metadata, category, emb):
        self.id = id_
        self.metadata = metadata
        self.category = category
        self.emb = emb


# ============================================================
# DISTANCE METRICS
# ============================================================

def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))


def cosine(a, b):
    dot = sum(a[i] * b[i] for i in range(len(a)))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))

    if na < 1e-9 or nb < 1e-9:
        return 1.0

    return 1.0 - (dot / (na * nb))


def manhattan(a, b):
    return sum(abs(a[i] - b[i]) for i in range(len(a)))


def get_dist_fn(name):
    if name == "cosine":
        return cosine
    if name == "manhattan":
        return manhattan
    return euclidean


# ============================================================
# BRUTE FORCE
# ============================================================

class BruteForce:

    def __init__(self):
        self.items = []

    def insert(self, v):
        self.items.append(v)

    def remove(self, id_):
        self.items = [x for x in self.items if x.id != id_]

    def knn(self, q, k, dist_fn):
        result = []

        for item in self.items:
            d = dist_fn(q, item.emb)
            result.append((d, item.id))

        result.sort()
        return result[:k]


# ============================================================
# KD TREE
# ============================================================

class KDNode:

    def __init__(self, item):
        self.item = item
        self.left = None
        self.right = None


class KDTree:

    def __init__(self, dims):
        self.root = None
        self.dims = dims

    def insert(self, item):
        self.root = self._insert(self.root, item, 0)

    def _insert(self, node, item, depth):

        if node is None:
            return KDNode(item)

        axis = depth % self.dims

        if item.emb[axis] < node.item.emb[axis]:
            node.left = self._insert(node.left, item, depth + 1)
        else:
            node.right = self._insert(node.right, item, depth + 1)

        return node

    def knn(self, q, k, dist_fn):
        heap = []

        def search(node, depth):
            if not node:
                return

            d = dist_fn(q, node.item.emb)

            if len(heap) < k:
                heapq.heappush(heap, (-d, node.item.id))
            else:
                if d < -heap[0][0]:
                    heapq.heapreplace(heap, (-d, node.item.id))

            axis = depth % self.dims
            diff = q[axis] - node.item.emb[axis]

            closer = node.left if diff < 0 else node.right
            farther = node.right if diff < 0 else node.left

            search(closer, depth + 1)

            if len(heap) < k or abs(diff) < -heap[0][0]:
                search(farther, depth + 1)

        search(self.root, 0)

        result = [(-d, id_) for d, id_ in heap]
        result.sort()

        return result

    def rebuild(self, items):
        self.root = None

        for item in items:
            self.insert(item)


# ============================================================
# HNSW
# ============================================================

class HNSW:

    class Node:
        def __init__(self, item, max_layer):
            self.item = item
            self.max_layer = max_layer
            self.neighbors = [[] for _ in range(max_layer + 1)]

    def __init__(self, M=16):
        self.G = {}
        self.M = M
        self.entry = None
        self.top_layer = -1

    def random_level(self):
        lvl = 0

        while random.random() < 0.5:
            lvl += 1

        return lvl

    def insert(self, item, dist_fn):

        lvl = self.random_level()

        node = HNSW.Node(item, lvl)

        self.G[item.id] = node

        if self.entry is None:
            self.entry = item.id
            self.top_layer = lvl
            return

        for other_id, other_node in self.G.items():

            if other_id == item.id:
                continue

            d = dist_fn(item.emb, other_node.item.emb)

            other_node.neighbors[0].append((d, item.id))
            node.neighbors[0].append((d, other_id))

        for node_id in self.G:
            self.G[node_id].neighbors[0].sort()

            self.G[node_id].neighbors[0] = \
                self.G[node_id].neighbors[0][:self.M]

    def knn(self, q, k, dist_fn):

        result = []

        for node_id, node in self.G.items():
            d = dist_fn(q, node.item.emb)
            result.append((d, node_id))

        result.sort()

        return result[:k]

    def remove(self, id_):

        if id_ not in self.G:
            return

        del self.G[id_]

        for node in self.G.values():

            for layer in node.neighbors:
                layer[:] = [x for x in layer if x[1] != id_]

    def info(self):
        layers = defaultdict(int)
        edges = defaultdict(int)

        for node in self.G.values():
            for layer_index, neighbors in enumerate(node.neighbors):
                layers[layer_index] += 1
                edges[layer_index] += len(neighbors)

        return {
            "nodes": len(self.G),
            "M": self.M,
            "entry": self.entry,
            "topLayer": self.top_layer,
            "nodesPerLayer": dict(sorted(layers.items())),
            "edgesPerLayer": dict(sorted(edges.items()))
        }


# ============================================================
# VECTOR DATABASE
# ============================================================

class VectorDB:

    def __init__(self, dims):

        self.store = {}

        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW()

        self.next_id = 1

        self.lock = threading.Lock()

        self.dims = dims

    def insert(self, metadata, category, emb, dist_fn):

        with self.lock:

            item = VectorItem(
                self.next_id,
                metadata,
                category,
                emb
            )

            self.store[item.id] = item

            self.bf.insert(item)
            self.kdt.insert(item)
            self.hnsw.insert(item, dist_fn)

            self.next_id += 1

            return item.id

    def remove(self, id_):

        with self.lock:

            if id_ not in self.store:
                return False

            del self.store[id_]

            self.bf.remove(id_)
            self.hnsw.remove(id_)

            remaining = list(self.store.values())

            self.kdt.rebuild(remaining)

            return True

    def search(self, q, k, metric, algo):

        dist_fn = get_dist_fn(metric)

        start = time.perf_counter()

        if algo == "bruteforce":
            raw = self.bf.knn(q, k, dist_fn)

        elif algo == "kdtree":
            raw = self.kdt.knn(q, k, dist_fn)

        else:
            raw = self.hnsw.knn(q, k, dist_fn)

        latency_us = int((time.perf_counter() - start) * 1_000_000)

        hits = []

        for d, id_ in raw:

            if id_ in self.store:

                item = self.store[id_]

                hits.append({
                    "id": item.id,
                    "metadata": item.metadata,
                    "category": item.category,
                    "embedding": item.emb,
                    "distance": d
                })

        return {
            "results": hits,
            "latencyUs": latency_us,
            "algo": algo,
            "metric": metric
        }

    def benchmark(self, q, k, metric):

        dist_fn = get_dist_fn(metric)

        def measure(fn):
            start = time.perf_counter()
            fn()
            return int((time.perf_counter() - start) * 1_000_000)

        bf_us = measure(lambda: self.bf.knn(q, k, dist_fn))
        kd_us = measure(lambda: self.kdt.knn(q, k, dist_fn))
        hnsw_us = measure(lambda: self.hnsw.knn(q, k, dist_fn))

        return {
            "bruteforceUs": bf_us,
            "kdtreeUs": kd_us,
            "hnswUs": hnsw_us,
            "itemCount": len(self.store)
        }


# ============================================================
# OLLAMA CLIENT
# ============================================================

class OllamaClient:

    def __init__(self,
                 host="http://127.0.0.1:11434",
                 embed_model="nomic-embed-text",
                 gen_model="llama3.2"):

        self.host = host
        self.embed_model = embed_model
        self.gen_model = gen_model

    def is_available(self):

        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            return r.status_code == 200
        except:
            return False

    def embed(self, text):

        try:
            r = requests.post(
                f"{self.host}/api/embeddings",
                json={
                    "model": self.embed_model,
                    "prompt": text
                },
                timeout=60
            )

            if r.status_code != 200:
                return []

            return r.json()["embedding"]

        except:
            return []

    def generate(self, prompt):

        try:
            r = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.gen_model,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=180
            )

            if r.status_code != 200:
                return "Generation failed"

            return r.json()["response"]

        except Exception as e:
            return str(e)


# ============================================================
# DOCUMENT DB
# ============================================================

class DocumentDB:

    def __init__(self):

        self.store = {}

        self.hnsw = HNSW()
        self.bf = BruteForce()

        self.next_id = 1

    def insert(self, title, text, emb):

        item = {
            "id": self.next_id,
            "title": title,
            "text": text,
            "embedding": emb
        }

        self.store[self.next_id] = item

        vi = VectorItem(
            self.next_id,
            title,
            "doc",
            emb
        )

        self.hnsw.insert(vi, cosine)
        self.bf.insert(vi)

        self.next_id += 1

        return item["id"]

    def search(self, q, k):

        raw = self.hnsw.knn(q, k, cosine)

        result = []

        for d, id_ in raw:

            if id_ in self.store:
                result.append((d, self.store[id_]))

        return result

    def remove(self, id_):
        if id_ not in self.store:
            return False

        del self.store[id_]
        self.hnsw.remove(id_)
        self.bf.remove(id_)
        return True


# ============================================================
# TEXT CHUNKER
# ============================================================

def chunk_text(text, chunk_words=250, overlap_words=30):

    words = text.split()

    if len(words) <= chunk_words:
        return [text]

    chunks = []

    step = chunk_words - overlap_words

    for i in range(0, len(words), step):

        chunk = words[i:i + chunk_words]

        chunks.append(" ".join(chunk))

        if i + chunk_words >= len(words):
            break

    return chunks


# ============================================================
# INIT
# ============================================================

db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()


# ============================================================
# DEMO DATA
# ============================================================

def demo_vec(seed, anchors):
    random.seed(seed)
    emb = [0.04 * random.random() for _ in range(DIMS)]
    for index, value in anchors.items():
        emb[index] = value + 0.04 * random.random()
    return emb


DEMO_ITEMS = [
    ("Linked List Data Structure", "cs", {0: 0.91, 1: 0.82, 2: 0.72, 3: 0.65}),
    ("Binary Search Tree", "cs", {0: 0.88, 1: 0.79, 2: 0.76, 3: 0.68}),
    ("Hash Table Lookup", "cs", {0: 0.86, 1: 0.74, 2: 0.70, 3: 0.61}),
    ("Operating System Scheduler", "cs", {0: 0.82, 1: 0.77, 2: 0.69, 3: 0.66}),
    ("Neural Network Embeddings", "cs", {0: 0.90, 1: 0.84, 2: 0.78, 3: 0.72}),
    ("Linear Algebra Matrices", "math", {4: 0.90, 5: 0.82, 6: 0.73, 7: 0.67}),
    ("Eigenvalues And Eigenvectors", "math", {4: 0.93, 5: 0.84, 6: 0.75, 7: 0.70}),
    ("Calculus Derivatives", "math", {4: 0.86, 5: 0.79, 6: 0.72, 7: 0.65}),
    ("Probability Distribution", "math", {4: 0.83, 5: 0.76, 6: 0.74, 7: 0.63}),
    ("Graph Theory Paths", "math", {4: 0.88, 5: 0.80, 6: 0.77, 7: 0.69}),
    ("Sushi Rice And Fish", "food", {8: 0.92, 9: 0.82, 10: 0.73, 11: 0.64}),
    ("Fresh Pasta Recipe", "food", {8: 0.86, 9: 0.78, 10: 0.70, 11: 0.67}),
    ("Chocolate Dessert", "food", {8: 0.84, 9: 0.81, 10: 0.74, 11: 0.68}),
    ("Vegetable Curry", "food", {8: 0.89, 9: 0.76, 10: 0.71, 11: 0.63}),
    ("Coffee Brewing", "food", {8: 0.81, 9: 0.74, 10: 0.69, 11: 0.60}),
    ("Basketball Fast Break", "sports", {12: 0.91, 13: 0.82, 14: 0.73, 15: 0.67}),
    ("Football Match Strategy", "sports", {12: 0.88, 13: 0.78, 14: 0.75, 15: 0.64}),
    ("Tennis Serve Practice", "sports", {12: 0.84, 13: 0.80, 14: 0.71, 15: 0.66}),
    ("Marathon Training", "sports", {12: 0.82, 13: 0.75, 14: 0.70, 15: 0.62}),
    ("Cricket Bowling", "sports", {12: 0.87, 13: 0.77, 14: 0.72, 15: 0.65}),
]


for seed, (metadata, category, anchors) in enumerate(DEMO_ITEMS, start=1):
    db.insert(metadata, category, demo_vec(seed, anchors), cosine)


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def home():
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VectorDB Python</title>
  <style>
    :root {
      --bg: #eef3f6;
      --ink: #101820;
      --muted: #60707c;
      --line: #cbd7df;
      --panel: #ffffff;
      --panel-2: #f7fafb;
      --header: #0b1720;
      --accent: #0b7a75;
      --accent-dark: #075f5b;
      --accent-2: #d97706;
      --danger: #b42318;
      --ok: #16703a;
      --shadow: 0 16px 45px rgba(16, 24, 32, 0.12);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background: var(--bg);
      font-family: Arial, Helvetica, sans-serif;
      line-height: 1.45;
    }
    header {
      background: var(--header);
      color: #fff;
      border-bottom: 4px solid var(--accent-2);
    }
    .wrap {
      width: min(1220px, calc(100% - 32px));
      margin: 0 auto;
    }
    .top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      min-height: 96px;
    }
    .brand { display: grid; gap: 4px; }
    h1 { margin: 0; font-size: 34px; letter-spacing: 0; }
    .subtitle { color: #aebbc5; font-size: 14px; }
    main { padding: 24px 0 44px; }
    .status {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      font-size: 14px;
    }
    .pill {
      border: 1px solid rgba(255,255,255,0.2);
      background: rgba(255,255,255,0.08);
      border-radius: 999px;
      padding: 7px 11px;
      color: #dce6eb;
      font-weight: 700;
    }
    .pill.ok { color: #d7fbe4; border-color: rgba(67, 181, 107, 0.65); background: rgba(22, 112, 58, 0.22); }
    .pill.bad { color: #ffd7d2; border-color: rgba(180, 35, 24, 0.65); background: rgba(180, 35, 24, 0.22); }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 390px;
      gap: 22px;
      align-items: start;
    }
    .stack { display: grid; gap: 18px; }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      padding: 18px;
    }
    .section-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 14px;
      margin-bottom: 12px;
    }
    h2 { margin: 0; font-size: 22px; }
    .hint { margin: 3px 0 0; color: var(--muted); font-size: 13px; }
    .tag {
      border-radius: 999px;
      background: #fff4df;
      color: #8a4a00;
      border: 1px solid #f5d39b;
      padding: 5px 9px;
      font-size: 12px;
      font-weight: 800;
      white-space: nowrap;
    }
    label {
      display: block;
      margin: 12px 0 6px;
      color: #354653;
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
    }
    input, textarea, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 12px 12px;
      font: inherit;
      background: #fff;
      color: var(--ink);
    }
    input:focus, textarea:focus, select:focus {
      outline: 3px solid rgba(11, 122, 117, 0.16);
      border-color: var(--accent);
    }
    textarea { min-height: 132px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
    .actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
    button {
      border: 1px solid var(--accent);
      background: var(--accent);
      color: #fff;
      border-radius: 6px;
      padding: 12px 15px;
      cursor: pointer;
      font: inherit;
      font-weight: 800;
      box-shadow: 0 8px 18px rgba(11, 122, 117, 0.22);
    }
    button:hover {
      background: var(--accent-dark);
    }
    button.secondary {
      background: #fff;
      color: var(--accent);
      box-shadow: none;
    }
    button.secondary:hover { background: #eef8f7; }
    .panel {
      position: sticky;
      top: 18px;
      background: #101820;
      color: #fff;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      box-shadow: var(--shadow);
    }
    .panel h2 { color: #fff; font-size: 18px; }
    .result {
      display: grid;
      gap: 10px;
      margin-top: 12px;
    }
    .item {
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      border-left: 5px solid var(--accent);
    }
    .item strong { display: block; margin-bottom: 4px; }
    .meta { color: var(--muted); font-size: 13px; }
    .panel .item {
      background: rgba(255,255,255,0.07);
      border-color: rgba(255,255,255,0.14);
      color: #fff;
    }
    .panel .meta { color: #b7c4ce; }
    pre {
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
      background: #071017;
      color: #e8f0f2;
      border-radius: 8px;
      padding: 12px;
      min-height: 72px;
      border: 1px solid rgba(255,255,255,0.12);
    }
    @media (max-width: 880px) {
      .grid { grid-template-columns: 1fr; }
      .row { grid-template-columns: 1fr; }
      .top { align-items: flex-start; flex-direction: column; padding: 16px 0; }
      .panel { position: static; }
      h1 { font-size: 28px; }
    }
  </style>
</head>
<body>
  <header>
    <div class="wrap top">
      <div class="brand">
        <h1>VectorDB Python</h1>
        <div class="subtitle">Local vector search, document embeddings, and RAG with Ollama</div>
      </div>
      <div class="status" id="status"></div>
    </div>
  </header>
  <main class="wrap grid">
    <div class="stack">
      <section>
        <div class="section-head">
          <div>
            <h2>Demo Search</h2>
            <p class="hint">Compare HNSW, KD-Tree, and brute force on semantic 16D vectors.</p>
          </div>
          <span class="tag">20 vectors</span>
        </div>
        <label for="vector">16D vector</label>
        <input id="vector" value="0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1">
        <div class="row">
          <div>
            <label for="algo">Algorithm</label>
            <select id="algo">
              <option value="hnsw">HNSW</option>
              <option value="kdtree">KD-Tree</option>
              <option value="bruteforce">Brute Force</option>
            </select>
          </div>
          <div>
            <label for="metric">Metric</label>
            <select id="metric">
              <option value="cosine">Cosine</option>
              <option value="euclidean">Euclidean</option>
              <option value="manhattan">Manhattan</option>
            </select>
          </div>
          <div>
            <label for="k">K</label>
            <input id="k" type="number" value="5" min="1" max="20">
          </div>
        </div>
        <div class="actions">
          <button onclick="searchVectors()">Search</button>
          <button class="secondary" onclick="benchmark()">Compare All</button>
        </div>
        <div class="result" id="searchResult"></div>
      </section>

      <section>
        <div class="section-head">
          <div>
            <h2>Documents</h2>
            <p class="hint">Insert notes, articles, or paragraphs as searchable chunks.</p>
          </div>
          <span class="tag">nomic embed</span>
        </div>
        <label for="title">Title</label>
        <input id="title" value="Dynamic Programming Notes">
        <label for="docText">Text</label>
        <textarea id="docText">Dynamic programming solves problems by breaking them into overlapping subproblems, storing intermediate answers, and reusing those answers to avoid repeated work.</textarea>
        <div class="actions">
          <button onclick="insertDocument()">Embed And Insert</button>
          <button class="secondary" onclick="loadDocs()">Refresh List</button>
        </div>
        <div class="result" id="docResult"></div>
      </section>

      <section>
        <div class="section-head">
          <div>
            <h2>Ask AI</h2>
            <p class="hint">Retrieve matching chunks and answer using the local LLM.</p>
          </div>
          <span class="tag">RAG</span>
        </div>
        <label for="question">Question</label>
        <input id="question" value="What is dynamic programming?">
        <div class="actions">
          <button onclick="askAI()">Ask</button>
        </div>
        <div class="result" id="answerResult"></div>
      </section>
    </div>
    <aside class="panel">
      <h2>Database</h2>
      <div id="stats"></div>
      <h2 style="margin-top:18px">HNSW</h2>
      <pre id="hnsw">Loading...</pre>
      <h2 style="margin-top:18px">API Output</h2>
      <pre id="log">Ready.</pre>
    </aside>
  </main>
  <script>
    const log = (data) => {
      document.getElementById("log").textContent =
        typeof data === "string" ? data : JSON.stringify(data, null, 2);
    };

    async function getJSON(url, options) {
      const response = await fetch(url, options);
      const data = await response.json();
      if (!response.ok) throw data;
      return data;
    }

    async function refresh() {
      const status = await getJSON("/status");
      document.getElementById("status").innerHTML = `
        <span class="pill ${status.ollamaAvailable ? "ok" : "bad"}">Ollama ${status.ollamaAvailable ? "ONLINE" : "OFFLINE"}</span>
        <span class="pill">${status.embedModel}</span>
        <span class="pill">${status.genModel}</span>
        <span class="pill">${status.demoCount} demo</span>
        <span class="pill">${status.docCount} docs</span>`;

      const stats = await getJSON("/stats");
      document.getElementById("stats").innerHTML = `
        <div class="item">
          <strong>${stats.demoCount} demo vectors</strong>
          <div class="meta">${stats.dimensions} dimensions</div>
          <div class="meta">${stats.algorithms.join(", ")}</div>
          <div class="meta">${stats.metrics.join(", ")}</div>
        </div>`;

      document.getElementById("hnsw").textContent =
        JSON.stringify(await getJSON("/hnsw-info"), null, 2);
    }

    async function searchVectors() {
      try {
        const params = new URLSearchParams({
          v: document.getElementById("vector").value,
          k: document.getElementById("k").value,
          metric: document.getElementById("metric").value,
          algo: document.getElementById("algo").value
        });
        const data = await getJSON(`/search?${params}`);
        document.getElementById("searchResult").innerHTML = data.results.map(item => `
          <div class="item">
            <strong>${item.metadata}</strong>
            <div class="meta">${item.category} | distance ${item.distance.toFixed(4)}</div>
          </div>`).join("");
        log(data);
      } catch (err) {
        log(err);
      }
    }

    async function benchmark() {
      try {
        const params = new URLSearchParams({
          v: document.getElementById("vector").value,
          k: document.getElementById("k").value,
          metric: document.getElementById("metric").value
        });
        const data = await getJSON(`/benchmark?${params}`);
        document.getElementById("searchResult").innerHTML = `
          <div class="item"><strong>HNSW</strong><div class="meta">${data.hnswUs} us</div></div>
          <div class="item"><strong>KD-Tree</strong><div class="meta">${data.kdtreeUs} us</div></div>
          <div class="item"><strong>Brute Force</strong><div class="meta">${data.bruteforceUs} us</div></div>`;
        log(data);
      } catch (err) {
        log(err);
      }
    }

    async function insertDocument() {
      try {
        const data = await getJSON("/doc/insert", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            title: document.getElementById("title").value,
            text: document.getElementById("docText").value
          })
        });
        log(data);
        await loadDocs();
        await refresh();
      } catch (err) {
        log(err);
      }
    }

    async function loadDocs() {
      const docs = await getJSON("/doc/list");
      document.getElementById("docResult").innerHTML = docs.length
        ? docs.map(doc => `<div class="item"><strong>${doc.title}</strong><div class="meta">chunk ${doc.id}</div></div>`).join("")
        : `<div class="item"><strong>No documents yet</strong></div>`;
      log(docs);
    }

    async function askAI() {
      try {
        document.getElementById("answerResult").innerHTML = `<div class="item"><strong>Thinking...</strong></div>`;
        const data = await getJSON("/doc/ask", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            question: document.getElementById("question").value,
            k: 3
          })
        });
        document.getElementById("answerResult").innerHTML = `
          <div class="item"><strong>Answer</strong><div>${data.answer}</div></div>
          ${data.contexts.map(ctx => `<div class="item"><strong>${ctx.title}</strong><div class="meta">distance ${ctx.distance.toFixed(4)}</div></div>`).join("")}`;
        log(data);
      } catch (err) {
        log(err);
      }
    }

    refresh().then(loadDocs).then(searchVectors).catch(log);
  </script>
</body>
</html>
"""


@app.route("/status")
def status():

    return jsonify({
        "ollamaAvailable": ollama.is_available(),
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "demoCount": len(db.store),
        "docCount": len(doc_db.store)
    })


@app.route("/items")
def items():
    return jsonify([
        {
            "id": item.id,
            "metadata": item.metadata,
            "category": item.category,
            "embedding": item.emb
        }
        for item in db.store.values()
    ])


@app.route("/stats")
def stats():
    return jsonify({
        "demoCount": len(db.store),
        "docCount": len(doc_db.store),
        "dimensions": db.dims,
        "algorithms": ["hnsw", "kdtree", "bruteforce"],
        "metrics": ["cosine", "euclidean", "manhattan"]
    })


@app.route("/hnsw-info")
def hnsw_info():
    return jsonify(db.hnsw.info())


@app.route("/search")
def search():

    v = request.args.get("v", "")
    if not v:
        return jsonify({"error": "Missing query vector. Use ?v=f1,f2,..."}), 400

    q = [float(x) for x in v.split(",")]
    if len(q) != DIMS:
        return jsonify({"error": f"Expected {DIMS} vector values"}), 400

    k = int(request.args.get("k", 5))
    metric = request.args.get("metric", "cosine")
    algo = request.args.get("algo", "hnsw")

    return jsonify(
        db.search(q, k, metric, algo)
    )


@app.route("/insert", methods=["POST"])
def insert():

    data = request.json
    if len(data["embedding"]) != DIMS:
        return jsonify({"error": f"Expected {DIMS} vector values"}), 400

    id_ = db.insert(
        data["metadata"],
        data["category"],
        data["embedding"],
        cosine
    )

    return jsonify({"id": id_})


@app.route("/delete/<int:id_>", methods=["DELETE"])
def delete(id_):

    ok = db.remove(id_)

    return jsonify({"ok": ok})


@app.route("/benchmark")
def benchmark():

    v = request.args.get("v", "")
    if not v:
        return jsonify({"error": "Missing query vector. Use ?v=f1,f2,..."}), 400

    q = [float(x) for x in v.split(",")]
    if len(q) != DIMS:
        return jsonify({"error": f"Expected {DIMS} vector values"}), 400

    k = int(request.args.get("k", 5))

    metric = request.args.get("metric", "cosine")

    return jsonify(
        db.benchmark(q, k, metric)
    )


# ============================================================
# DOCUMENT RAG
# ============================================================

@app.route("/doc/list")
def doc_list():
    return jsonify([
        {
            "id": item["id"],
            "title": item["title"],
            "text": item["text"]
        }
        for item in doc_db.store.values()
    ])


@app.route("/doc/delete/<int:id_>", methods=["DELETE"])
def doc_delete(id_):
    return jsonify({"ok": doc_db.remove(id_)})


@app.route("/doc/insert", methods=["POST"])
def doc_insert():

    data = request.json

    title = data["title"]
    text = data["text"]

    chunks = chunk_text(text)

    ids = []

    for chunk in chunks:

        emb = ollama.embed(chunk)

        if not emb:
            return jsonify({
                "error": "Ollama unavailable"
            })

        id_ = doc_db.insert(title, chunk, emb)

        ids.append(id_)

    return jsonify({
        "ids": ids,
        "chunks": len(chunks)
    })


@app.route("/doc/search", methods=["POST"])
def doc_search():

    data = request.json

    question = data["question"]

    k = data.get("k", 3)

    q_emb = ollama.embed(question)
    if not q_emb:
        return jsonify({"error": "Ollama unavailable"}), 503

    hits = doc_db.search(q_emb, k)

    return jsonify({
        "contexts": [
            {
                "id": item["id"],
                "title": item["title"],
                "distance": d
            }
            for d, item in hits
        ]
    })


@app.route("/doc/ask", methods=["POST"])
def doc_ask():

    data = request.json

    question = data["question"]

    k = data.get("k", 3)

    q_emb = ollama.embed(question)
    if not q_emb:
        return jsonify({"error": "Ollama unavailable"}), 503

    hits = doc_db.search(q_emb, k)
    if not hits:
        return jsonify({
            "answer": "No documents have been inserted yet.",
            "contexts": []
        })

    context = ""

    for i, (d, item) in enumerate(hits):

        context += f"[{i+1}] {item['title']}\n"
        context += item["text"]
        context += "\n\n"

    prompt = f"""
You are a helpful AI assistant.

Context:
{context}

Question:
{question}

Answer:
"""

    answer = ollama.generate(prompt)

    return jsonify({
        "answer": answer,
        "contexts": [
            {
                "id": item["id"],
                "title": item["title"],
                "distance": d
            }
            for d, item in hits
        ]
    })


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("================================")
    print("Vector Database Running")
    print("http://localhost:8080")
    print("================================")

    app.run(
        host="0.0.0.0",
        port=8080,
        debug=True
    )
