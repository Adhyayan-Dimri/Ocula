import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from ..config import LANCEDB_PATH

# Check for LanceDB
try:
    import lancedb
    import pyarrow as pa
    HAS_LANCEDB = True
except ImportError:
    HAS_LANCEDB = False

# Simple local sentence embedding simulator if sentence_transformers isn't loaded
class LightweightEmbedding:
    def __init__(self):
        self.dim = 384
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self.has_real_model = True
        except Exception:
            self.has_real_model = False

    def embed_text(self, text: str) -> List[float]:
        if self.has_real_model:
            vec = self.model.encode(text)
            return vec.tolist()
        # Fallback hash-based deterministic pseudo-embedding (unit normalized)
        np.random.seed(abs(hash(text)) % (2**32))
        v = np.random.randn(self.dim).astype(np.float32)
        v /= (np.linalg.norm(v) + 1e-6)
        return v.tolist()

embedder = LightweightEmbedding()

class VectorStore:
    def __init__(self):
        self.use_lancedb = HAS_LANCEDB
        self.table = None
        self.in_memory_records = []
        self._init_store()

    def _init_store():
        pass

    def _init_store(self):
        if self.use_lancedb:
            try:
                db = lancedb.connect(str(LANCEDB_PATH))
                schema = pa.schema([
                    pa.field("vector", pa.list_(pa.float32(), 384)),
                    pa.field("event_id", pa.string()),
                    pa.field("video_id", pa.string()),
                    pa.field("category", pa.string()),
                    pa.field("t_start", pa.float32()),
                    pa.field("t_end", pa.float32()),
                    pa.field("summary", pa.string())
                ])
                if "events" in db.table_names():
                    self.table = db.open_table("events")
                else:
                    self.table = db.create_table("events", schema=schema)
            except Exception as e:
                print(f"[LanceDB Warning] Falling back to in-memory vector store: {e}")
                self.use_lancedb = False

    def add_event(self, event_id: str, summary: str, video_id: str, category: str, t_start: float, t_end: float):
        vector = embedder.embed_text(summary)
        data = {
            "vector": vector,
            "event_id": event_id,
            "video_id": video_id,
            "category": category,
            "t_start": float(t_start),
            "t_end": float(t_end),
            "summary": summary
        }
        if self.use_lancedb and self.table is not None:
            try:
                self.table.add([data])
                return
            except Exception:
                pass
        self.in_memory_records.append(data)

    def search(self, query_text: str, limit: int = 5, category_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        query_vec = np.array(embedder.embed_text(query_text), dtype=np.float32)
        
        if self.use_lancedb and self.table is not None:
            try:
                q = self.table.search(query_vec.tolist()).limit(limit)
                if category_filter and category_filter != "all":
                    q = q.where(f"category = '{category_filter}'")
                results = q.to_list()
                return results
            except Exception as e:
                print(f"[LanceDB Search Error] {e}, falling back to in-memory")

        # In-memory cosine similarity search fallback
        scored = []
        for rec in self.in_memory_records:
            if category_filter and category_filter != "all" and rec["category"] != category_filter:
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
                "score": cosine_sim
            })
            
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]

vector_store = VectorStore()
