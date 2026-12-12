"""
Scikit-Learn Powered RAG Engine for Apex SmartHealth Hospital Navigation.
Handles document loading, TF-IDF vectorization, cosine similarity ranking,
and context retrieval for clinical departments and map routes.
"""

import json
import os
from typing import Any, Dict, List, Tuple
import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class TfidfRAGEngine:
    """RAG Vector engine using Scikit-Learn TfidfVectorizer & Cosine Similarity."""

    def __init__(self, depts_path: str, maps_path: str):
        self.depts_path = depts_path
        self.maps_path = maps_path
        self.departments: List[Dict[str, Any]] = []
        self.maps: Dict[str, Dict[str, Any]] = {}
        self.doc_chunks: List[Dict[str, Any]] = []
        self.corpus: List[str] = []
        
        self.vectorizer = None
        self.tfidf_matrix = None
        
        self.load_data()
        self.build_index()

    def load_data(self):
        with open(self.depts_path, "r", encoding="utf-8") as f:
            self.departments = json.load(f)

        with open(self.maps_path, "r", encoding="utf-8") as f:
            maps_list = json.load(f)
            self.maps = {m["destination_dept_id"]: m for m in maps_list}

        self.doc_chunks = []
        self.corpus = []
        for dept in self.departments:
            dept_id = dept["dept_id"]
            map_info = self.maps.get(dept_id, {})
            
            symptoms_str = " ".join(dept.get("symptoms_handled", []))
            landmarks_str = " ".join(map_info.get("visual_landmarks", []))
            
            content_text = (
                f"{dept['name']} {dept['building']} {dept['floor']} {dept['wing']} "
                f"Triage: {dept['triage_level']} Symptoms: {symptoms_str} "
                f"Landmarks: {landmarks_str} Hours: {dept['operating_hours']}"
            )

            chunk_obj = {
                "dept_id": dept_id,
                "dept_name": dept["name"],
                "content_text": content_text,
                "dept_metadata": dept,
                "map_metadata": map_info
            }
            self.doc_chunks.append(chunk_obj)
            self.corpus.append(content_text)

    def build_index(self):
        if SKLEARN_AVAILABLE:
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)
        else:
            # Fallback index if sklearn is missing
            self.vectorizer = None
            self.tfidf_matrix = None

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        if not query.strip():
            return [(self.doc_chunks[0], 0.1)]

        if SKLEARN_AVAILABLE and self.vectorizer is not None:
            query_vec = self.vectorizer.transform([query])
            similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
            
            scored_indices = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)
            results = []
            for idx, score in scored_indices[:top_k]:
                results.append((self.doc_chunks[idx], float(round(score, 4))))
            return results
        else:
            # Simple keyword overlap fallback
            q_tokens = set(query.lower().split())
            results = []
            for chunk in self.doc_chunks:
                c_tokens = set(chunk["content_text"].lower().split())
                score = len(q_tokens.intersection(c_tokens)) / max(len(q_tokens), 1)
                results.append((chunk, round(score, 4)))
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]

    def get_map_context_for_dept(
        self, dept_id: str, accessibility_needed: bool = False
    ) -> Dict[str, Any]:
        """Builds map routing and 2D spatial coordinate context for a department ID."""
        map_info = self.maps.get(dept_id, {})

        if accessibility_needed:
            directions = map_info.get("wheelchair_accessible_route", map_info.get("step_by_step_directions", []))
            coordinates = map_info.get("wheelchair_coordinates", map_info.get("standard_coordinates", []))
            route_mode = "Wheelchair / Stretcher Step-Free Route"
        else:
            directions = map_info.get("step_by_step_directions", [])
            coordinates = map_info.get("standard_coordinates", [])
            route_mode = "Standard Walking Route"

        return {
            "origin": map_info.get("origin", "Main Entrance / Help Desk"),
            "destination_dept_id": dept_id,
            "floor_level": map_info.get("floor_level", "Ground Floor"),
            "route_mode": route_mode,
            "directions": directions,
            "coordinates": coordinates,
            "standard_coordinates": map_info.get("standard_coordinates", []),
            "wheelchair_coordinates": map_info.get("wheelchair_coordinates", []),
            "node_count": len(coordinates),
            "landmarks": map_info.get("visual_landmarks", []),
            "elevator_stair_notes": map_info.get("elevator_stair_notes", "")
        }

    def retrieve_clinical_and_route(
        self, symptom_query: str, accessibility_needed: bool = False
    ) -> Dict[str, Any]:
        """Exposes context retrieval for multi-agent pipeline."""
        retrieved_list = self.retrieve(symptom_query, top_k=3)
        top_chunk, top_score = retrieved_list[0]
        
        dept = top_chunk["dept_metadata"]
        map_context = self.get_map_context_for_dept(dept["dept_id"], accessibility_needed)

        return {
            "top_match_department": dept,
            "top_match_score": top_score,
            "retrieved_chunks": [
                {
                    "dept_id": chunk["dept_id"],
                    "dept_name": chunk["dept_name"],
                    "similarity_score": score,
                    "preview_text": chunk["content_text"][:140] + "...",
                    "floor_level": chunk["map_metadata"].get("floor_level", dept.get("floor")),
                    "spatial_node_count": len(
                        chunk["map_metadata"].get(
                            "wheelchair_coordinates" if accessibility_needed else "standard_coordinates", []
                        )
                    )
                }
                for chunk, score in retrieved_list
            ],
            "map_context": map_context
        }

    def get_vector_index_metadata(self) -> Dict[str, Any]:
        vocab_size = len(self.vectorizer.vocabulary_) if (SKLEARN_AVAILABLE and self.vectorizer) else 0
        matrix_shape = str(self.tfidf_matrix.shape) if (SKLEARN_AVAILABLE and self.tfidf_matrix is not None) else "N/A"
        
        return {
            "total_documents_indexed": len(self.doc_chunks),
            "vocabulary_size": vocab_size,
            "departments_list": [d["name"] for d in self.departments],
            "vector_matrix_shape": matrix_shape,
            "search_algorithm": "Scikit-Learn TfidfVectorizer (N-gram 1-2, Sublinear TF) + Cosine Similarity" if SKLEARN_AVAILABLE else "Fallback Keyword Matcher"
        }
