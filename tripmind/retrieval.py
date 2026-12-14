"""Local lexical and sparse-vector knowledge retrieval."""
from __future__ import annotations

from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
from typing import Dict, List

from .config import PROJECT_ROOT
from .models import UserProfile
from .text import profile_query, tokens


class LocalKnowledgeRetriever:
    """Lexical retrieval over the bundled demo knowledge catalog."""

    def __init__(self, path: str | Path | None = None):
        path = (
            Path(path)
            if path
            else PROJECT_ROOT / "data" / "knowledge" / "travel_knowledge.json"
        )
        self.docs: List[Dict] = json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(tokens(text))

    def retrieve_documents(self, profile: UserProfile, top_k: int = 5) -> List[Dict]:
        query = " ".join(
            [
                profile.country,
                profile.city,
                profile.travel_group,
                profile.pace,
                *profile.interests,
                *profile.special_preferences,
            ]
        )
        q = self._tokens(query)
        scored = []
        for doc in self.docs:
            if doc.get("city", "*") not in {profile.city, "*", ""}:
                continue
            if doc.get("country", "*") not in {profile.country, "*", ""}:
                continue
            haystack = " ".join(
                [
                    doc.get("title", ""),
                    doc.get("text", ""),
                    " ".join(doc.get("tags", [])),
                    doc.get("country", ""),
                    doc.get("city", ""),
                ]
            )
            d = self._tokens(haystack)
            overlap = len(q & d)
            city_bonus = 3 if doc.get("city") in ("*", profile.city) else 0
            country_bonus = (
                1
                if doc.get("country", "*") in ("*", "", profile.country)
                else 0
            )
            scored.append((overlap + city_bonus + country_bonus, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{**doc,"score":score} for score,doc in scored[:max(0,top_k)] if score>0]


class VectorKnowledgeRetriever:
    """City-filtered cosine search over the verified TF-IDF index."""
    def __init__(self, folder: str | Path):
        import joblib
        from scipy import sparse
        self.folder=Path(folder)
        # Only artifacts generated and checksummed by our local pipeline are loaded.
        self.vectorizer=joblib.load(self.folder/"vectorizer.joblib")
        self.matrix=sparse.load_npz(self.folder/"tfidf.npz")
        with closing(sqlite3.connect(self.folder/"documents.sqlite")) as db:
            self.metadata=db.execute("SELECT row_idx,city,country,language,doc_id FROM documents ORDER BY row_idx").fetchall()
        if len(self.metadata)!=self.matrix.shape[0]:
            raise ValueError("Knowledge metadata/vector row mismatch")

    def retrieve_documents(self, profile, top_k: int = 5) -> list[dict]:
        if top_k<=0: return []
        eligible=[r for r in self.metadata if r[1] in {profile.city,"*"} and r[2] in {profile.country,"*",""}]
        if not eligible: return []
        indices=[r[0] for r in eligible]
        query=self.vectorizer.transform([profile_query(profile)])
        scores=(self.matrix[indices]@query.T).toarray().ravel()
        ranked=sorted(zip(eligible,scores),key=lambda x:(x[0][1]==profile.city,float(x[1]),x[0][3]=="zh",x[0][4]),reverse=True)
        docs=[]
        with closing(sqlite3.connect(self.folder/"documents.sqlite")) as db:
            for meta,score in ranked:
                if score<=0: continue
                doc=json.loads(db.execute("SELECT metadata FROM documents WHERE row_idx=?",(meta[0],)).fetchone()[0])
                doc["score"]=float(score); docs.append(doc)
                if len(docs)==top_k: break
        return docs


@lru_cache(maxsize=2)
def load_vector_retriever(folder: str) -> VectorKnowledgeRetriever:
    return VectorKnowledgeRetriever(folder)
