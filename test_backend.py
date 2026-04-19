"""NexusPulse AI - Full Integration Test Suite

Tests all API endpoints across all phases:
  Phase 1: Health, Upload, Sessions
  Phase 2: Query routing (summary, specific_query)
  Phase 4: RAG ingestion and document Q&A
  Phase 5: Forecasting models

Usage:
  1. Start backend:  uvicorn main:app --reload --port 8000
  2. Place CSV + PDFs in project directory
  3. Run tests:      python test_backend.py

Requirements: pip install requests
"""

import requests
import time
import sys
import os

BASE_URL = "http://localhost:8000"
CSV_FILE = "nexus_pulse_dataset_en.csv"
PDF_FILES = [
    "return_cancellation_policy.pdf",
    "regional_sales_strategy.pdf",
    "product_inventory_guide.pdf",
]

G = "\033[92m"
R = "\033[91m"
Y = "\033[93m"
B = "\033[94m"
W = "\033[97m"
D = "\033[0m"
BOLD = "\033[1m"


class TestRunner:
    def __init__(self):
        self.results = {}
        self.session_id = None
        self.start_time = None

    def ok(self, msg):
        print(f"    {G}PASS{D}  {msg}")

    def fail(self, msg):
        print(f"    {R}FAIL{D}  {msg}")

    def info(self, msg):
        print(f"    {B}INFO{D}  {msg}")

    def phase(self, name):
        print(f"\n{BOLD}{Y}{'─'*60}")
        print(f"  {name}")
        print(f"{'─'*60}{D}")

    def section(self, name):
        print(f"\n  {W}{BOLD}{name}{D}")

    def run_test(self, name, fn):
        try:
            result = fn()
            self.results[name] = result
            return result
        except Exception as e:
            self.fail(f"{name}: {e}")
            self.results[name] = False
            return False

    def get(self, path, timeout=10):
        return requests.get(f"{BASE_URL}{path}", timeout=timeout)

    def post(self, path, json_data=None, files=None, timeout=120):
        return requests.post(f"{BASE_URL}{path}", json=json_data, files=files, timeout=timeout)

    def find_file(self, filename):
        for path in [filename, f"data/{filename}", f"../{filename}", f"uploads/{filename}"]:
            if os.path.exists(path):
                return path
        return None

    # ── PHASE 1 ──────────────────────────────────────────
    def test_phase1(self):
        self.phase("PHASE 1 -- Core Infrastructure")

        self.section("Health Check")
        def t_health():
            r = self.get("/api/health")
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "ok"
            self.ok(f"Server running -- v{data['version']} ({data['environment']})")
            return True
        if not self.run_test("health", t_health):
            self.fail("Server not reachable!")
            return False

        self.section("Root Endpoint")
        def t_root():
            r = self.get("/")
            assert r.status_code == 200
            self.ok(f"{r.json()['name']} v{r.json()['version']}")
            return True
        self.run_test("root", t_root)

        self.section("File Validation")
        def t_invalid():
            r = self.post("/api/upload", files={"file": ("test.txt", b"hello", "text/plain")})
            assert r.status_code == 400
            self.ok("Invalid file type rejected")
            return True
        self.run_test("invalid_upload", t_invalid)

        self.section("CSV Upload")
        def t_upload():
            global CSV_FILE
            path = self.find_file(CSV_FILE)
            if not path:
                self.fail(f"CSV not found: {CSV_FILE}")
                return False
            with open(path, "rb") as f:
                r = self.post("/api/upload", files={"file": (CSV_FILE, f, "text/csv")})
            assert r.status_code == 200
            data = r.json()
            self.session_id = data["session_id"]
            fi = data["file_info"]
            self.ok(f"Uploaded -- session: {self.session_id}")
            self.info(f"{fi['filename']}: {fi['row_count']} rows, {len(fi['columns'])} cols")
            assert fi["row_count"] == 1000
            return True
        if not self.run_test("upload", t_upload):
            return False

        self.section("Session Management")
        def t_sessions():
            r = self.get("/api/sessions")
            assert r.status_code == 200 and len(r.json()) > 0
            self.ok(f"Listed {len(r.json())} session(s)")
            r2 = self.get(f"/api/sessions/{self.session_id}")
            assert r2.status_code == 200
            self.ok(f"Retrieved session {self.session_id}")
            return True
        self.run_test("sessions", t_sessions)

        def t_invalid_session():
            r = self.post("/api/query", json_data={"query": "test", "session_id": "fake123"})
            assert r.status_code == 404
            self.ok("Invalid session returns 404")
            return True
        self.run_test("invalid_session", t_invalid_session)

        return True

    # ── PHASE 2 ──────────────────────────────────────────
    def test_phase2(self):
        self.phase("PHASE 2 -- Query Pipeline")
        if not self.session_id:
            self.fail("No session -- skipping")
            return False

        queries = [
            ("summary",       "Bu veri seti icin bir yonetici ozeti olustur",      "summary",        True,  True),
            ("cancellations",  "En cok iade edilen urun kategorisi hangisi?",       "specific_query", True,  False),
            ("stock",          "Stok seviyesi 10 altindaki urunler hangileri?",     "specific_query", True,  False),
            ("region_revenue", "Bolge bazinda gelir dagilimi goster",               "specific_query", True,  False),
        ]

        for name, query, expected_type, expect_charts, expect_kpis in queries:
            self.section(f"Query: {name}")
            def make_test(n=name, q=query, et=expected_type, ec=expect_charts, ek=expect_kpis):
                def t():
                    r = self.post("/api/query", json_data={"query": q, "session_id": self.session_id})
                    assert r.status_code == 200
                    data = r.json()
                    assert data["query_type"] == et, f"Expected {et}, got {data['query_type']}"
                    self.ok(f"Type: {data['query_type']} | Time: {data['processing_time']}s")
                    if ec:
                        assert len(data["charts"]) > 0, "Expected charts"
                        self.ok(f"Charts: {[c['title'] for c in data['charts']]}")
                    if ek:
                        assert len(data["kpis"]) > 0, "Expected KPIs"
                        self.ok(f"KPIs: {[k['label'] for k in data['kpis']]}")
                    self.info(f"Response: {data['text'][:100].replace(chr(10), ' ')}...")
                    return True
                return t
            self.run_test(name, make_test())
            time.sleep(2)

        return True

    # ── PHASE 4 ──────────────────────────────────────────
    def test_phase4(self):
        self.phase("PHASE 4 -- RAG Pipeline")

        self.section("RAG Status")
        def t_stats():
            r = self.get("/api/rag/stats")
            assert r.status_code == 200
            data = r.json()
            self.ok(f"Initialized: {data['initialized']} | Files: {len(data['ingested_files'])} | Chunks: {data['total_chunks']}")
            return data
        stats = self.run_test("rag_stats", t_stats)

        already = isinstance(stats, dict) and stats.get("initialized", False)
        if not already:
            self.section("PDF Ingestion")
            pdf_path = None
            for pdf in PDF_FILES:
                found = self.find_file(pdf)
                if found:
                    pdf_path = found
                    break
            if pdf_path:
                def t_ingest():
                    with open(pdf_path, "rb") as f:
                        r = self.post("/api/rag/ingest",
                                      files={"file": (os.path.basename(pdf_path), f, "application/pdf")})
                    assert r.status_code == 200
                    self.ok(f"Ingested: {r.json()['message']}")
                    return True
                self.run_test("rag_ingest", t_ingest)
            else:
                self.info("No PDFs found -- RAG query tests may be limited")

        rag_queries = [
            ("rag_return",   "VR Headset icin iade kosullari nelerdir?"),
            ("rag_warranty", "Smart Watch garanti suresi ne kadar?"),
            ("rag_strategy", "What is the revenue target for Middle East?"),
        ]

        for name, query in rag_queries:
            self.section(f"RAG: {name}")
            def make_rag(n=name, q=query):
                def t():
                    r = self.post("/api/query", json_data={"query": q, "session_id": self.session_id})
                    assert r.status_code == 200
                    data = r.json()
                    assert data["query_type"] == "rag_query"
                    self.ok(f"Type: rag_query | Time: {data['processing_time']}s")
                    self.info(f"Answer: {data['text'][:120].replace(chr(10), ' ')}...")
                    if data.get("tables"):
                        self.ok(f"Sources: {len(data['tables'][0]['rows'])} doc(s)")
                    return True
                return t
            self.run_test(name, make_rag())
            time.sleep(2)

        return True

    # ── PHASE 5 ──────────────────────────────────────────
    def test_phase5(self):
        self.phase("PHASE 5 -- Forecasting")
        if not self.session_id:
            self.fail("No session -- skipping")
            return False

        self.section("Available Models")
        def t_models():
            r = self.get("/api/forecast/models")
            assert r.status_code == 200
            for m in r.json()["models"]:
                status = "available" if m["available"] else "not installed"
                print(f"      {m['name']}: {status}")
            return True
        self.run_test("forecast_models", t_models)

        self.section("Forecast via Chat")
        def t_chat():
            r = self.post("/api/query", json_data={
                "query": "Gelecek 3 ay icin satis tahmini yap",
                "session_id": self.session_id,
            })
            assert r.status_code == 200
            data = r.json()
            assert data["query_type"] == "forecast"
            self.ok(f"Type: forecast | Time: {data['processing_time']}s")
            if data.get("charts"):
                self.ok(f"Charts: {[c['title'] for c in data['charts']]}")
            if data.get("kpis"):
                for kpi in data["kpis"]:
                    print(f"      {kpi['label']}: {kpi['value']}")
            if data.get("tables"):
                for row in data["tables"][0]["rows"]:
                    print(f"      {' | '.join(row)}")
            return True
        self.run_test("forecast_chat", t_chat)
        time.sleep(3)

        self.section("Direct Forecast API")
        def t_direct():
            r = self.post("/api/forecast/run", json_data={
                "session_id": self.session_id,
                "periods": 3,
            })
            assert r.status_code == 200
            data = r.json()
            self.ok(f"Best model: {data['best_model']}")
            self.info(f"Historical: {data['historical_months']}m | Forecast: {data['forecast_months']}m")
            for row in data["comparison"]:
                print(f"      {row['Model']}: MAE={row['MAE']} RMSE={row['RMSE']}")
            return True
        self.run_test("forecast_direct", t_direct)
        time.sleep(2)

        self.section("Product Forecast")
        def t_product():
            r = self.post("/api/forecast/run", json_data={
                "session_id": self.session_id,
                "periods": 3,
                "product_category": "Robot Vacuum",
            })
            assert r.status_code == 200
            data = r.json()
            assert data["product_filter"] == "Robot Vacuum"
            self.ok(f"Robot Vacuum -- Best: {data['best_model']}")
            return True
        self.run_test("forecast_product", t_product)

        return True

    # ── RUNNER ───────────────────────────────────────────
    def run_all(self):
        print(f"\n{BOLD}{'='*60}")
        print(f"  NexusPulse AI -- Full Integration Test Suite")
        print(f"  Target: {BASE_URL}")
        print(f"{'='*60}{D}")

        self.start_time = time.time()

        try:
            requests.get(f"{BASE_URL}/api/health", timeout=5)
        except requests.ConnectionError:
            self.fail("Server not reachable!")
            print(f"\n  {Y}Start the server first:{D}")
            print(f"    uvicorn main:app --reload --port 8000\n")
            sys.exit(1)

        p1 = self.test_phase1()
        if p1 and self.session_id:
            self.test_phase2()
            self.test_phase4()
            self.test_phase5()

        elapsed = round(time.time() - self.start_time, 1)
        passed = sum(1 for v in self.results.values() if v)
        failed = sum(1 for v in self.results.values() if not v)

        print(f"\n{BOLD}{'='*60}")
        print(f"  RESULTS")
        print(f"{'='*60}{D}")
        for name, result in self.results.items():
            icon = f"{G}PASS{D}" if result else f"{R}FAIL{D}"
            print(f"  {icon}  {name}")
        print(f"\n  {G}{passed} passed{D} / {R}{failed} failed{D} / {len(self.results)} total")
        print(f"  Duration: {elapsed}s")
        print(f"{'='*60}\n")
        sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    TestRunner().run_all()
