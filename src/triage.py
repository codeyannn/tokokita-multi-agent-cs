"""Triage Agent: classifies incoming tickets into 10 intents via fine-tuned IndoBERT (with Gemini fallback)."""

import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LORA_DIR = BASE_DIR / "models" / "triage_lora"
DEFAULT_MODEL_DIR = DEFAULT_LORA_DIR if (DEFAULT_LORA_DIR / "adapter_config.json").exists() else BASE_DIR / "models" / "triage"

VALID_INTENTS = [
    "cancel_order",
    "track_order",
    "delivery_period",
    "delivery_options",
    "change_shipping_address",
    "get_refund",
    "track_refund",
    "check_refund_policy",
    "payment_issue",
    "complaint",
]

TRIAGE_FALLBACK_PROMPT = f"""Kamu adalah Triage Agent klasifikasi intent layanan pelanggan TokoKita.
Pilih TEPAT SATU intent dari daftar berikut, atau "out_of_scope" jika di luar layanan toko:
{", ".join(VALID_INTENTS)}, out_of_scope

Balas HANYA dalam format JSON valid tanpa markdown:
{{"intent": "<nama_intent>", "confidence": 0.90}}"""


def classify_with_gemini(text: str) -> tuple[str, float, str]:
    """Fallback zero-shot intent classifier using Gemini."""
    from src.llm import generate_content

    resp, used_model = generate_content(
        f"Pesan pelanggan:\n{text}",
        system_instruction=TRIAGE_FALLBACK_PROMPT,
        temperature=0.0,
    )
    raw = (resp.text or "").strip()
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            intent = str(parsed.get("intent", "out_of_scope")).strip()
            conf = float(parsed.get("confidence", 0.75))
            if intent in VALID_INTENTS or intent == "out_of_scope":
                return intent, round(min(max(conf, 0.0), 1.0), 4), f"gemini_fallback:{used_model}"
        except (ValueError, TypeError):
            pass
    for intent in VALID_INTENTS:
        if intent in raw:
            return intent, 0.70, f"gemini_fallback:{used_model}"
    return "out_of_scope", 0.50, f"gemini_fallback:{used_model}"


class TriageAgent:
    """Loads fine-tuned IndoBERT if present; falls back to Gemini when missing or low-confidence."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, conf_threshold: float = 0.85):
        self.model_dir = Path(model_dir)
        self.conf_threshold = conf_threshold
        self._tokenizer = None
        self._model = None
        self._device = None
        self._model_kind = "indobert_finetuned"
        self._loaded = False

    @property
    def is_lora_model(self) -> bool:
        return (self.model_dir / "adapter_config.json").exists()

    @property
    def has_local_model(self) -> bool:
        return self.is_lora_model or (self.model_dir / "config.json").exists()

    def _load_local(self):
        if self._loaded or not self.has_local_model:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.is_lora_model:
            from peft import PeftModel

            adapter_cfg = json.loads((self.model_dir / "adapter_config.json").read_text(encoding="utf-8"))
            base_name = adapter_cfg["base_model_name_or_path"]
            id2label = {i: lbl for i, lbl in enumerate(VALID_INTENTS)}
            label2id = {lbl: i for i, lbl in enumerate(VALID_INTENTS)}
            tok_src = str(self.model_dir) if (self.model_dir / "tokenizer_config.json").exists() else base_name
            self._tokenizer = AutoTokenizer.from_pretrained(tok_src)
            # Base IndoBERT checkpoint ships with 5-label head; resize to our 10 intents before loading LoRA adapter
            base_model = AutoModelForSequenceClassification.from_pretrained(
                base_name,
                num_labels=len(VALID_INTENTS),
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
            self._model = PeftModel.from_pretrained(base_model, str(self.model_dir)).to(self._device)
            self._model_kind = "indobert_lora"
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            self._model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir)).to(self._device)
            self._model_kind = "indobert_finetuned"
        self._model.eval()
        self._loaded = True

    def predict(self, text: str, allow_llm_fallback: bool = True) -> dict:
        """Return intent, confidence, source, and whether LLM API was called."""
        if self.has_local_model:
            try:
                import torch

                self._load_local()
            except ImportError:
                if not allow_llm_fallback:
                    return {"intent": "out_of_scope", "confidence": 0.0, "source": "local_deps_missing", "api_calls": 0}
                fb_intent, fb_conf, fb_src = classify_with_gemini(text)
                return {
                    "intent": fb_intent,
                    "confidence": fb_conf,
                    "source": f"{fb_src} (local_deps_missing)",
                    "api_calls": 1,
                }

            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self._device)
            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                idx = int(torch.argmax(probs).item())
                conf = round(float(probs[idx].item()), 4)
                intent = self._model.config.id2label[idx]
            if conf >= self.conf_threshold or not allow_llm_fallback:
                return {"intent": intent, "confidence": conf, "source": self._model_kind, "api_calls": 0}
            # Fine-tuned model is uncertain -> escalate classification to Gemini
            fb_intent, fb_conf, fb_src = classify_with_gemini(text)
            return {
                "intent": fb_intent,
                "confidence": fb_conf,
                "source": f"{fb_src} (low_conf={conf})",
                "api_calls": 1,
            }

        if not allow_llm_fallback:
            return {"intent": "out_of_scope", "confidence": 0.0, "source": "no_local_model", "api_calls": 0}
        fb_intent, fb_conf, fb_src = classify_with_gemini(text)
        return {"intent": fb_intent, "confidence": fb_conf, "source": f"{fb_src} (no_local_model)", "api_calls": 1}
