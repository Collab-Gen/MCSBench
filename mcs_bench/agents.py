"""Inference backends for recorded shopping screens."""

import base64
import json
import mimetypes
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class OracleAgent:
    """Construct a model response from the accepted action and visible facts."""

    @staticmethod
    def generate(step, interface="joint"):
        label = step["action"]
        token = label["type"][0]
        if token == "CLICK":
            boxes = label["target_bbox_1000"]
            left, top, right, bottom = boxes[0] if isinstance(boxes[0], list) else boxes
            action = {"type": "click", "point": [(left + right) // 2, (top + bottom) // 2]}
        elif token == "TYPE":
            action = {"type": "type", "text": label["input_text"]}
        elif token.startswith("SCROLL_"):
            action = {"type": "scroll", "point": [500, 500], "direction": token[7:].lower()}
        else:
            names = {"TASK_COMPLETE": "finished", "HOME": "press_home",
                     "PRESS_BACK": "press_back", "PRESS_ENTER": "press_enter", "WAIT": "wait"}
            action = {"type": names[token]}

        result = {"action": action}
        if interface == "joint":
            facts = step.get("memory_checkpoint") or []
            result["evidence"] = [{"content": fact["content"], "bbox": fact["bbox_1000"],
                                   "memory_worthy": True} for fact in facts]
            result["memory_update"] = [{"content": fact["content"], "source_step": step["step_id"]}
                                       for fact in facts]
        return json.dumps(result, ensure_ascii=False)


class OpenAICompatAgent:
    """Request a multimodal chat completion from an OpenAI-compatible server."""

    def __init__(self, model, *, base_url=None, api_key=None, max_tokens=512, timeout=120):
        self.model = model
        base = base_url or os.getenv("MCS_API_BASE") or os.getenv("OPENAI_BASE_URL")
        if not base:
            raise ValueError("Set OPENAI_BASE_URL or MCS_API_BASE, or supply --base_url.")
        self.url = base.rstrip("/") + "/chat/completions"
        self.api_key = api_key or os.getenv("MCS_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, system_prompt, user_prompt, images):
        content = []
        for path in map(Path, images):
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
        content.append({"type": "text", "text": user_prompt})
        payload = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system_prompt},
                                {"role": "user", "content": content}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Chat completion failed with HTTP {exc.code} ({exc.reason})") from None
        answer = data["choices"][0]["message"]["content"]
        if isinstance(answer, list):
            return "".join(part.get("text", "") for part in answer if part.get("type") == "text")
        return answer or ""


class GeminiAgent:
    """Use the Gemini generate-content API with the original image bytes."""

    def __init__(self, model, *, base_url=None, api_key=None, max_tokens=512, timeout=120):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError("Install mcs-bench[gemini] to use the Gemini backend.") from exc
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY or supply --api_key.")
        base = base_url or os.getenv("MCS_API_BASE")
        options = {"timeout": int(timeout * 1000)}
        if base:
            options["base_url"] = base
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(**options))
        self.types = types
        self.model = model
        self.max_tokens = max_tokens

    def generate(self, system_prompt, user_prompt, images):
        parts = []
        for path in map(Path, images):
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            parts.append(self.types.Part.from_bytes(data=path.read_bytes(), mime_type=mime))
        parts.append(user_prompt)
        config = self.types.GenerateContentConfig(
            system_instruction=system_prompt, temperature=0, max_output_tokens=self.max_tokens
        )
        answer = self.client.models.generate_content(model=self.model, contents=parts, config=config)
        return answer.text or ""
