"""
Open-Source LLM Inference Engine for Apex SmartHealth Hospital Assistant.
Supports:
1. Hugging Face Transformers pipeline (google/flan-t5-base / flan-t5-small)
2. Local Ollama REST endpoint (llama3.2:3b via http://localhost:11434/api/generate)
3. Zero-crash deterministic local fallback for fast evaluation
"""

import time
import requests
from typing import Any, Dict, Optional

# Attempt loading Hugging Face transformers
HF_AVAILABLE = False
try:
    import torch
    from transformers import pipeline
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


class OpenSourceLLMEngine:
    """Manager for Open-Source LLM inference with HF Transformers and Ollama integration."""

    _hf_pipeline = None

    @classmethod
    def get_hf_pipeline(cls):
        """Lazy load and cache Hugging Face Flan-T5 pipeline."""
        if not HF_AVAILABLE:
            return None
            
        if cls._hf_pipeline is None:
            try:
                # Use flan-t5-small or flan-t5-base for lightweight local inference
                cls._hf_pipeline = pipeline(
                    "text2text-generation",
                    model="google/flan-t5-small",
                    max_length=256
                )
            except Exception:
                cls._hf_pipeline = None
        return cls._hf_pipeline

    @staticmethod
    def query_ollama(prompt: str, model_name: str = "llama3.2:3b", timeout: float = 3.0) -> Optional[str]:
        """Queries local Ollama REST API endpoint."""
        try:
            url = "http://localhost:11434/api/generate"
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False
            }
            resp = requests.post(url, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("response", "").strip()
        except Exception:
            return None
        return None

    @staticmethod
    def _fallback_inference(prompt: str, task: str) -> str:
        """Deterministic local inference fallback to ensure zero-crash hackathon demos."""
        p_lower = prompt.lower()

        if task == "triage":
            if any(k in p_lower for k in ["chest pain", "shortness of breath", "heart attack", "unconscious", "stroke", "bleeding"]):
                return "COMPLAINT: Acute Chest Pain & Respiratory Distress | TRIAGE: EMERGENCY | SPECIALTY: Cardiology & Cardiac Care"
            elif any(k in p_lower for k in ["fracture", "swelling", "twisted ankle", "knee injury", "sprain"]):
                return "COMPLAINT: Musculoskeletal Joint Injury | TRIAGE: URGENT | SPECIALTY: Orthopedics & Joint Care"
            elif any(k in p_lower for k in ["mri", "ct scan", "x-ray", "ultrasound", "blood test", "thyroid"]):
                return "COMPLAINT: Diagnostic Scan / Lab Request | TRIAGE: DIAGNOSTIC | SPECIALTY: Radiology & Diagnostic Imaging"
            elif any(k in p_lower for k in ["child", "toddler", "pediatric", "vaccine"]):
                return "COMPLAINT: Pediatric Checkup | TRIAGE: ROUTINE | SPECIALTY: Pediatrics & Child Health"
            else:
                return "COMPLAINT: General Medical Query | TRIAGE: ROUTINE | SPECIALTY: General Outpatient OPD"

        elif task == "synthesis":
            return (
                "Empathetic Patient Itinerary: We have categorized your query and mapped your route to the specialized department. "
                "Please follow the turn-by-turn landmark navigation steps provided below, check in at the designated token counter, "
                "and ensure you carry all required past prescriptions and photo identification."
            )
        else:
            return "Local Open-Source LLM Reasoning Completed."

    def generate(self, prompt: str, task: str = "triage", provider: str = "HuggingFace (google/flan-t5-base)") -> Dict[str, Any]:
        """Main inference method returning generation text, latency, token count, and metadata."""
        start_time = time.time()
        fallback_used = False
        generated_text = ""
        model_name = "google/flan-t5-small"

        if "Ollama" in provider:
            model_name = "llama3.2:3b"
            ollama_out = self.query_ollama(prompt, model_name=model_name, timeout=3.0)
            if ollama_out:
                generated_text = ollama_out
            else:
                fallback_used = True
                generated_text = f"[Ollama Offline Fallback] {self._fallback_inference(prompt, task)}"
        else:
            # Hugging Face provider
            hf_pipe = self.get_hf_pipeline()
            if hf_pipe is not None:
                try:
                    res = hf_pipe(prompt)
                    generated_text = res[0]["generated_text"].strip()
                except Exception:
                    fallback_used = True
                    generated_text = f"[HF CPU Fallback] {self._fallback_inference(prompt, task)}"
            else:
                fallback_used = True
                generated_text = f"[Open-Source LLM Fallback Engine] {self._fallback_inference(prompt, task)}"

        elapsed_ms = int((time.time() - start_time) * 1000)
        prompt_tokens = len(prompt.split())

        return {
            "generated_text": generated_text,
            "model_name": model_name,
            "provider": provider,
            "latency_ms": elapsed_ms,
            "prompt_tokens": prompt_tokens,
            "prompt_text": prompt,
            "fallback_used": fallback_used
        }


# Cache global engine instance
def get_llm_engine() -> OpenSourceLLMEngine:
    return OpenSourceLLMEngine()
