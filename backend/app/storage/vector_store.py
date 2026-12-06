import os
from typing import List, Dict, Any, Optional
import numpy as np
from ..config import LANCEDB_PATH, CLOUD_LITE

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

if CLOUD_LITE:
    HAS_LANCEDB = False
else:
    try:
        import lancedb
        import pyarrow as pa
        HAS_LANCEDB = True
    except ImportError:
        HAS_LANCEDB = False


class LightweightEmbedding:
    def __init__(self):
        self.dim = 384
        self.model = None
        self.has_real_model = False
        if os.environ.get("OCULA_CLOUD_LITE", "0") == "1" or os.environ.get("OCULA_DISABLE_EMBEDDER", "0") == "1":
            print("[RAG] Running in low-memory cloud mode (keyword + lightweight hash vectors).")
            return
        try:
            from sentence_transformers import SentenceTransformer
            try:
                self.model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            except Exception:
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.has_real_model = True
            print("[RAG] SentenceTransformer all-MiniLM-L6-v2 loaded (384-dim semantic embeddings).")
        except Exception as e:
            print(f"[RAG Notice] SentenceTransformer unavailable ({e}); using fallback hash embeddings.")
            self.has_real_model = False

    def embed_text(self, text: str) -> List[float]:
        if self.has_real_model and self.model is not None:
            vec = self.model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        np.random.seed(abs(hash(text)) % (2**32))
        v = np.random.randn(self.dim).astype(np.float32)
        v /= (np.linalg.norm(v) + 1e-6)
        return v.tolist()


embedder = LightweightEmbedding()


class VectorStore:
    def __init__(self):
        self.use_lancedb = HAS_LANCEDB
        self.table = None
        self.in_memory_records: List[Dict[str, Any]] = []
        self._init_store()

    def _init_store(self):
        if not self.use_lancedb:
            return
        try:
            db = lancedb.connect(str(LANCEDB_PATH))
            schema = pa.schema([
                pa.field("vector", pa.list_(pa.float32(), 384)),
                pa.field("event_id", pa.string()),
                pa.field("video_id", pa.string()),
                pa.field("category", pa.string()),
                pa.field("t_start", pa.float32()),
                pa.field("t_end", pa.float32()),
                pa.field("summary", pa.string()),
            ])
            if "events" in db.table_names():
                self.table = db.open_table("events")
            else:
                self.table = db.create_table("events", schema=schema)
            print(f"[RAG] LanceDB connected at {LANCEDB_PATH} ({self.table.count_rows()} indexed events).")
        except Exception as e:
            print(f"[LanceDB Warning] Falling back to in-memory vector store: {e}")
            self.use_lancedb = False

    def delete_video(self, video_id: str):
        if not video_id:
            return
        safe_vid = video_id.replace("'", "''")
        if self.use_lancedb and self.table is not None:
            try:
                self.table.delete(f"video_id = '{safe_vid}'")
            except Exception as e:
                print(f"[LanceDB Delete Warning] {e}")
        self.in_memory_records = [r for r in self.in_memory_records if r.get("video_id") != video_id]

    def add_event(self, event_id: str, summary: str, video_id: str, category: str, t_start: float, t_end: float):
        rich_text = f"Video {video_id} | Category: {category.replace('_', ' ')} | Window {float(t_start):.1f}s-{float(t_end):.1f}s | {summary}"
        vector = embedder.embed_text(rich_text)
        data = {
            "vector": vector,
            "event_id": event_id,
            "video_id": video_id,
            "category": category,
            "t_start": float(t_start),
            "t_end": float(t_end),
            "summary": summary,
        }
        if self.use_lancedb and self.table is not None:
            try:
                safe_eid = event_id.replace("'", "''")
                self.table.delete(f"event_id = '{safe_eid}'")
                self.table.add([data])
                return
            except Exception as e:
                print(f"[LanceDB Add Warning] {e}")
        self.in_memory_records.append(data)

    def sync_from_sqlite(self, events: List[Dict[str, Any]]):
        """Backfill existing SQLite events into LanceDB if the vector table is empty."""
        if self.use_lancedb and self.table is not None:
            try:
                if self.table.count_rows() > 0:
                    return
            except Exception:
                pass
        for e in events:
            self.add_event(
                e["event_id"],
                e.get("summary", ""),
                e.get("video_id", "unknown"),
                e.get("category", "normal"),
                float(e.get("t_start", 0.0)),
                float(e.get("t_end", 0.0)),
            )

    def search(
        self,
        query_text: str,
        limit: int = 5,
        category_filter: Optional[str] = None,
        video_id_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_vec = np.array(embedder.embed_text(query_text), dtype=np.float32)

        if self.use_lancedb and self.table is not None:
            try:
                if self.table.count_rows() == 0:
                    return []
                q = self.table.search(query_vec.tolist()).limit(limit)
                clauses = []
                if category_filter and category_filter != "all":
                    safe_cat = category_filter.replace("'", "''")
                    clauses.append(f"category = '{safe_cat}'")
                if video_id_filter and video_id_filter != "all":
                    safe_vid = video_id_filter.replace("'", "''")
                    clauses.append(f"video_id = '{safe_vid}'")
                if clauses:
                    q = q.where(" AND ".join(clauses))
                raw_results = q.to_list()
                formatted = []
                for row in raw_results:
                    dist = float(row.get("_distance", 1.0))
                    sim = round(1.0 / (1.0 + max(0.0, dist)), 4)
                    formatted.append({
                        "event_id": row["event_id"],
                        "video_id": row["video_id"],
                        "category": row["category"],
                        "t_start": float(row["t_start"]),
                        "t_end": float(row["t_end"]),
                        "summary": row["summary"],
                        "score": sim,
                    })
                return formatted
            except Exception as e:
                print(f"[LanceDB Search Error] {e}, falling back to in-memory")

        scored = []
        for rec in self.in_memory_records:
            if category_filter and category_filter != "all" and rec["category"] != category_filter:
                continue
            if video_id_filter and video_id_filter != "all" and rec["video_id"] != video_id_filter:
                continue
            rec_vec = np.array(rec["vector"], dtype=np.float32)
            cosine_sim = float(np.dot(query_vec, rec_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(rec_vec) + 1e-7))
            scored.append({
                "event_id": rec["event_id"],
                "video_id": rec["video_id"],
                "category": rec["category"],
                "t_start": rec["t_start"],
                "t_end": rec["t_end"],
                "summary": rec["summary"],
                "score": round(cosine_sim, 4),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]


vector_store = VectorStore()
