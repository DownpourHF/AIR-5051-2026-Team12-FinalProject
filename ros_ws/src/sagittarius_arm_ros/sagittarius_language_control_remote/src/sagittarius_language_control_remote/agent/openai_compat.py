from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
from urllib import error, request

from ..errors import PlanningError
from ..llm_config import apply_llm_config


def parse_structure_spec_text(text: str) -> Dict[str, Any]:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            return json.loads(stripped[start : end + 1])
        raise


class OpenAICompatiblePlanner:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, api_key: Optional[str] = None):
        apply_llm_config()
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.environ.get("OPENAI_MODEL")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")

    def is_enabled(self) -> bool:
        return bool(self.model and self.api_key)

    def plan_structure(self, user_goal: str, config: dict) -> Dict[str, Any]:
        if not self.is_enabled():
            raise PlanningError("OpenAI-compatible planner is not configured.")

        prompt = {
            "task": "Convert the user's goal into a safe StructureSpec JSON.",
            "response_contract": "Return only a JSON object. Do not include Markdown fences, comments, or explanatory text.",
            "constraints": {
                "supported_colors": ["red", "green", "blue"],
                "source_slot": "R",
                "max_blocks": 10,
                "workspace": config["workspace"],
                "grid": config["grid"],
                "shape_rules": "No floating blocks, no bridges, no unsupported geometry. For every target with layer > 0, include a target at the same row and col on layer - 1 earlier in placement_order."
            },
            "required_schema": {
                "name": "string",
                "source_slot": "R",
                "grid": config["grid"],
                "targets": [
                    {
                        "label": "string",
                        "layer": "int",
                        "row": "int",
                        "col": "int",
                        "required_color": "string|null",
                        "any_color": "bool",
                        "placement_order": "int"
                    }
                ]
            },
            "user_goal": user_goal,
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": json.dumps(prompt, ensure_ascii=True)}],
            "temperature": 0.0,
        }
        req = request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer %s" % self.api_key},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as response:
                body = json.loads(response.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            if isinstance(text, list):
                text = "".join(item.get("text", "") for item in text if item.get("type") == "text")
            return parse_structure_spec_text(text)
        except (error.URLError, error.HTTPError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise PlanningError("Planning API call failed: %s" % exc)

