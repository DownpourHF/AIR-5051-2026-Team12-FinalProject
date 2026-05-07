from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
from urllib import error, request

from .llm_config import apply_llm_config
from .schemas import InspectionResult, StructureSpec


class OpenAICompatibleVisionInspector:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None):
        apply_llm_config()
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.environ.get("OPENAI_VISION_MODEL") or os.environ.get("OPENAI_MODEL")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

    def is_enabled(self) -> bool:
        return bool(self.model and self.api_key)

    def inspect(self, image_path: str, target_spec: StructureSpec, rule_result: InspectionResult) -> InspectionResult:
        if not self.is_enabled():
            rule_result.unsupported_observation = "multimodal_inspector_disabled"
            return rule_result

        image_file = Path(image_path)
        if not image_file.exists():
            rule_result.unsupported_observation = "inspection_image_missing"
            return rule_result

        mime = "image/png" if image_file.suffix.lower() == ".png" else "image/jpeg"
        encoded = base64.b64encode(image_file.read_bytes()).decode("ascii")
        prompt = {
            "instruction": (
                "Compare the current block structure against the target specification. "
                "Return JSON with keys: is_complete, missing_blocks, misplaced_blocks, recommended_fix."
            ),
            "target_spec": target_spec.to_dict(),
            "rule_result": rule_result.to_dict(),
        }
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps(prompt, ensure_ascii=True)},
                        {"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (mime, encoded)}},
                    ],
                }
            ],
            "temperature": 0.0,
        }
        req = request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer %s" % self.api_key,
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (error.URLError, error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            rule_result.unsupported_observation = "vision_api_error:%s" % exc
            return rule_result

        try:
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, list):
                text = "".join(item.get("text", "") for item in content if item.get("type") == "text")
            else:
                text = content
            parsed = json.loads(text)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            rule_result.unsupported_observation = "vision_response_parse_error"
            return rule_result

        return InspectionResult(
            is_complete=bool(parsed.get("is_complete", rule_result.is_complete)),
            missing_blocks=list(parsed.get("missing_blocks", rule_result.missing_blocks)),
            misplaced_blocks=list(parsed.get("misplaced_blocks", rule_result.misplaced_blocks)),
            unsupported_observation=parsed.get("unsupported_observation"),
            recommended_fix=parsed.get("recommended_fix", rule_result.recommended_fix),
        )

