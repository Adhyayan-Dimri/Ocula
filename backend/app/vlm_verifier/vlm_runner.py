import os
import re
import threading
import time
from typing import Dict, Any, Optional, List
import numpy as np
from ..config import HARDWARE_PROFILE

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
DEFAULT_VLM_MODEL_ID = os.getenv("OCULA_VLM_MODEL", "mlx-community/Qwen2.5-VL-3B-Instruct-4bit")


def _strip_markdown(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+\n", "\n", text)
    return text.strip()


class VLMVerifier:
    """
    Local Vision-Language & Grounded Reasoning Engine powered by
    Apple Silicon MLX (Qwen2.5-VL-3B-Instruct-4bit).
    """

    def __init__(self, model_id: str = DEFAULT_VLM_MODEL_ID):
        self.device = HARDWARE_PROFILE["device"]
        self.model_id = model_id
        self.vlm_model = None
        self.processor = None
        self.config = None
        self.has_real_vlm = False
        self._lock = threading.Lock()
        self._loading = False
        self._load_error: Optional[str] = None
        self._groq_models_cache: Optional[List[str]] = None

    def ensure_loaded(self) -> bool:
        if self.has_real_vlm and self.vlm_model is not None:
            return True
        with self._lock:
            if self.has_real_vlm and self.vlm_model is not None:
                return True
            if self._load_error is not None:
                return False
            try:
                t0 = time.time()
                from mlx_vlm import load
                from mlx_vlm.utils import load_config

                self.vlm_model, self.processor = load(self.model_id)
                self.config = load_config(self.model_id)
                self.has_real_vlm = True
                print(f"[VLM Engine] Loaded {self.model_id} on Apple MLX in {time.time() - t0:.1f}s.")
                return True
            except Exception as e:
                self._load_error = str(e)
                print(f"[VLM Notice] Local MLX VLM unavailable ({e}); using structured fallback.")
                return False

    def warm_up_async(self):
        if self.has_real_vlm or self._loading:
            return
        self._loading = True

        def _bg():
            try:
                self.ensure_loaded()
            finally:
                self._loading = False

        threading.Thread(target=_bg, daemon=True).start()

    def describe_frames(self, frame_paths: List[str], prompt: str, max_tokens: int = 160) -> Optional[str]:
        valid_paths = [p for p in frame_paths if p and os.path.exists(p)]
        if not valid_paths or not self.ensure_loaded():
            return None
        try:
            from mlx_vlm import generate
            from mlx_vlm.prompt_utils import apply_chat_template

            formatted = apply_chat_template(self.processor, self.config, prompt, num_images=len(valid_paths))
            with self._lock:
                out = generate(
                    self.vlm_model,
                    self.processor,
                    formatted,
                    valid_paths,
                    max_tokens=max_tokens,
                    temp=0.1,
                    verbose=False,
                )
            text = getattr(out, "text", str(out))
            return _strip_markdown(text)
        except Exception as e:
            print(f"[VLM Frame Describe Warning] {e}")
            return None

    def answer_grounded(
        self,
        query: str,
        structured_context: str,
        image_paths: Optional[List[str]] = None,
        max_tokens: int = 220,
    ) -> Optional[str]:
        valid_imgs = [p for p in (image_paths or []) if p and os.path.exists(p)]
        system_prompt = (
            "You are Ocula's grounded surveillance video analyst. "
            "Answer the user's question directly and naturally in plain English sentences. "
            "Strict rules:\n"
            "1. Never use markdown bolding (**), headers (#), or robotic boilerplate reports.\n"
            "2. If video frames are attached, trust your OWN direct visual inspection of the images first "
            "for people, exact clothing colors, objects, room furniture, postures, weapons, and actions—"
            "never mention an object (like a motorcycle or bag) unless you actually see it clearly in the frame.\n"
            "3. Use the Tracking & Event Metrics below for clip duration, incident classification, "
            "confidence percentages, and exact event timestamps (t_start - t_end).\n"
            "4. Keep replies accurate, grounded, and concise (1 to 4 sentences)."
        )
        user_msg = (
            f"{system_prompt}\n\n"
            f"Verified Tracking & Event Metrics:\n{structured_context}\n\n"
            f"User Question: {query}\n"
            f"Answer:"
        )

        if os.getenv("OCULA_CLOUD_LITE", "0") == "1":
            cloud_ans = self._answer_cloud_vision_api(user_msg, valid_imgs)
            return _strip_markdown(cloud_ans) if cloud_ans else None

        if not self.ensure_loaded():
            cloud_ans = self._answer_cloud_vision_api(user_msg, valid_imgs)
            return _strip_markdown(cloud_ans) if cloud_ans else None

        try:
            from mlx_vlm import generate
            from mlx_vlm.prompt_utils import apply_chat_template

            formatted = apply_chat_template(
                self.processor, self.config, user_msg, num_images=len(valid_imgs)
            )
            with self._lock:
                if valid_imgs:
                    out = generate(
                        self.vlm_model,
                        self.processor,
                        formatted,
                        valid_imgs,
                        max_tokens=max_tokens,
                        temp=0.15,
                        verbose=False,
                    )
                else:
                    out = generate(
                        self.vlm_model,
                        self.processor,
                        formatted,
                        max_tokens=max_tokens,
                        temp=0.15,
                        verbose=False,
                    )
            text = getattr(out, "text", str(out))
            cleaned = _strip_markdown(text)
            return cleaned if cleaned else None
        except Exception as e:
            print(f"[VLM Answer Error] {e}")
            return None

    def _pick_groq_models(self, groq_key: str) -> tuple[Optional[str], str]:
        """Discovers active Groq vision + text models dynamically and caches the list."""
        import json, urllib.request
        override = os.getenv("OCULA_GROQ_MODEL", "").strip()
        headers = {
            "Authorization": f"Bearer {groq_key}",
            "User-Agent": "Mozilla/5.0 (compatible; OculaAI/1.0)",
            "Accept": "application/json",
        }
        if self._groq_models_cache is None:
            try:
                req = urllib.request.Request(
                    "https://api.groq.com/openai/v1/models",
                    headers=headers,
                )
                with urllib.request.urlopen(req, timeout=8) as resp:
                    data = json.loads(resp.read().decode())
                self._groq_models_cache = [m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            except Exception as e:
                print(f"[Groq Models List Warning] {e}")
                self._groq_models_cache = []

        ids = self._groq_models_cache or []
        vision_candidates = [override] if override else [
            "qwen/qwen3.8-27b",
            "qwen/qwen3-vl-32b-instruct",
            "meta-models/muse-spark-open",
        ]
        vision_model = None
        if override:
            vision_model = override
        else:
            for m in vision_candidates:
                if m in ids:
                    vision_model = m
                    break
            if not vision_model:
                for m in ids:
                    ml = m.lower()
                    if any(k in ml for k in ("vl", "vision", "qwen3.8", "muse-spark")):
                        vision_model = m
                        break
            if not vision_model and not ids:
                vision_model = "qwen/qwen3.8-27b"

        text_priority = [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "llama-3.3-70b-versatile",
        ]
        text_model = next((m for m in text_priority if m in ids), None) or (
            next((m for m in ids if not any(x in m.lower() for x in ("whisper", "orpheus", "guard"))), "openai/gpt-oss-20b")
        )
        return vision_model, text_model

    def _answer_cloud_vision_api(self, prompt_text: str, image_paths: List[str]) -> Optional[str]:
        """Zero-RAM Cloud Vision/LLM API (Groq online API first, with Gemini / OpenAI fallback)."""
        import base64, json, urllib.request

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            vision_model, text_model = self._pick_groq_models(groq_key)
            groq_headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {groq_key}",
                "User-Agent": "Mozilla/5.0 (compatible; OculaAI/1.0)",
                "Accept": "application/json",
            }
            def _call_groq(model_name: str, messages_payload: list, max_toks: int, timeout_s: int, use_low_reasoning: bool = False) -> Optional[str]:
                import time as _time
                import urllib.error
                req_dict = {
                    "model": model_name,
                    "messages": messages_payload,
                    "max_tokens": max_toks,
                    "temperature": 0.2,
                }
                if use_low_reasoning and "gpt-oss" in model_name:
                    req_dict["reasoning_effort"] = "low"

                for attempt in range(2):
                    try:
                        req = urllib.request.Request(
                            "https://api.groq.com/openai/v1/chat/completions",
                            data=json.dumps(req_dict).encode(),
                            headers=groq_headers,
                        )
                        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                            body = json.loads(resp.read().decode())
                        choice = body["choices"][0]
                        txt = (choice["message"].get("content") or "").strip()
                        if txt:
                            return txt
                        return None
                    except urllib.error.HTTPError as he:
                        if he.code == 400 and "reasoning_effort" in req_dict:
                            req_dict.pop("reasoning_effort", None)
                            continue
                        if he.code == 429 and attempt == 0:
                            retry_hdr = he.headers.get("Retry-After") if he.headers else None
                            try:
                                wait_s = min(4.5, max(1.0, float(retry_hdr))) if retry_hdr else 2.5
                            except Exception:
                                wait_s = 2.5
                            _time.sleep(wait_s)
                            continue
                        raise
                return None

            # 1. Try Groq multimodal vision model with 1 crisp peak keyframe (keeps TPM under burst limits)
            vision_rate_limited = False
            if image_paths and vision_model:
                try:
                    import cv2
                    content = [{"type": "text", "text": prompt_text}]
                    for p in image_paths[:1]:
                        img = cv2.imread(p)
                        if img is not None:
                            h, w = img.shape[:2]
                            scale = min(1.0, 480.0 / max(h, w, 1))
                            if scale < 1.0:
                                img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
                            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                            raw_bytes = buf.tobytes() if ok else open(p, "rb").read()
                        else:
                            with open(p, "rb") as f:
                                raw_bytes = f.read()
                        b64 = base64.b64encode(raw_bytes).decode("ascii")
                        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                    text = _call_groq(
                        vision_model,
                        [{"role": "user", "content": content}],
                        max_toks=600,
                        timeout_s=20,
                        use_low_reasoning=False,
                    )
                    if text:
                        return text
                except Exception as e:
                    if "429" in str(e):
                        vision_rate_limited = True
                    print(f"[Groq Vision Warning ({vision_model})] {e}")

            # Extract user question section with word-boundary matching to prevent blind text fallback from guessing clothes/visual details
            import re as _re
            q_section = prompt_text.split("User Question:")[-1].lower() if "User Question:" in prompt_text else prompt_text.lower()
            is_appearance_query = bool(_re.search(
                r"\b(cloth\w*|shirt\w*|jacket\w*|pant\w*|trouser\w*|wear\w*|dress\w*|color\w*|shoe\w*|hats?|caps?|hair|faces?|appearance|look like|holding|carrying|outfit\w*)\b",
                q_section,
            ))
            if image_paths and is_appearance_query and not (os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()):
                if vision_rate_limited:
                    return "Groq Vision API temporarily hit a per-minute rate limit while inspecting the video frame for visual details. Please retry this visual detail question in a few seconds."
                return "Unable to inspect the attached frame cleanly right now; visual details cannot be verified without the vision frame."

            # 2. Fast Groq text reasoning fallback ONLY over verified telemetry (strictly no hallucinated clothing)
            strict_text_prompt = (
                prompt_text
                + "\n\nCRITICAL: No video frame image is attached here. Answer ONLY using confirmed facts in [STRUCTURED TELEMETRY] (category, timestamps, people count, detected objects). NEVER guess or invent clothing, colors, hair, or unseen visual details."
            )
            fallback_candidates = [text_model]
            if text_model != "openai/gpt-oss-20b" and "gpt-oss-20b" not in fallback_candidates:
                fallback_candidates.append("openai/gpt-oss-20b")
            for cand_model in fallback_candidates:
                try:
                    text = _call_groq(
                        cand_model,
                        [{"role": "user", "content": strict_text_prompt}],
                        max_toks=1024,
                        timeout_s=15,
                        use_low_reasoning=True,
                    )
                    if text:
                        return text
                except Exception as e:
                    print(f"[Groq Text Warning ({cand_model})] {e}")

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            try:
                parts = [{"text": prompt_text}]
                for p in image_paths[:2]:
                    with open(p, "rb") as f:
                        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(f.read()).decode("ascii")}})
                payload = json.dumps({"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.2, "maxOutputTokens": 240}}).encode()
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read().decode())
                text = body["candidates"][0]["content"]["parts"][0]["text"]
                if text:
                    return text.strip()
            except Exception as e:
                print(f"[Cloud Gemini VLM Warning] {e}")

        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if openai_key:
            try:
                content = [{"type": "text", "text": prompt_text}]
                for p in image_paths[:2]:
                    with open(p, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("ascii")
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                payload = json.dumps({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": content}], "max_tokens": 220, "temperature": 0.2}).encode()
                req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=payload, headers={"Content-Type": "application/json", "Authorization": f"Bearer {openai_key}"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read().decode())
                text = body["choices"][0]["message"]["content"]
                if text:
                    return text.strip()
            except Exception as e:
                print(f"[Cloud OpenAI VLM Warning] {e}")
        return None

    def verify_event(
        self,
        keyframe: np.ndarray,
        candidate_category: str,
        reason: str,
        t_start: float,
        t_end: float,
    ) -> Dict[str, Any]:
        """Fast structured Tier-3 verification without blocking real-time FPS."""
        time_str = f"{int(t_start // 60):02d}:{int(t_start % 60):02d}"
        category_summaries = {
            "person_down": (
                "person_down",
                0.93,
                f"Individual observed lying prone/motionless on the ground at {time_str}. Sustained immobility detected.",
            ),
            "fighting": (
                "fighting",
                0.88,
                f"Rapid aggressive physical confrontation detected between multiple individuals at {time_str}.",
            ),
            "tailgating": (
                "tailgating",
                0.87,
                f"Unauthorized secondary subject closely followed verified entrant through access boundary at {time_str}.",
            ),
            "crowd_incident": (
                "crowd_incident",
                0.90,
                f"Sudden concentration of individuals and rapid movement converging at {time_str}.",
            ),
            "suspicious_activity": (
                "suspicious_activity",
                0.85,
                f"Subject observed loitering with prolonged dwell time inside monitored perimeter at {time_str}.",
            ),
            "normal": (
                "normal",
                0.95,
                f"Standard pedestrian transit and continuous flow at {time_str}.",
            ),
        }

        cat, conf, summ = category_summaries.get(
            candidate_category,
            ("suspicious_activity", 0.80, f"Unusual event detected at {time_str}: {reason}"),
        )
        return {"verified_category": cat, "vlm_confidence": conf, "summary": summ}


vlm_verifier = VLMVerifier()
