"""Two model clients. The brain talks to Qwen3.8-Flash-Next. Perception, planning, and control talk to Qwen3-VL."""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
from typing import Any, Protocol
from urllib.request import Request, urlopen


class Vlm(Protocol):
    requires_image: bool

    def complete(
        self,
        prompt_id: str,
        prompt: str,
        image_paths: list[str],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        ...


SEAT_PROMPT = """你是瓦片拆装工位的检查员。只根据图像判断电钻头是否已经塞进指定螺孔。
不要根据文字猜测。偏移只用工具坐标系，单位毫米，远离孔心为正。
只输出一个 JSON 对象，不要输出其它文字：
{"seated": true 或 false, "offset_mm": {"x": 0, "y": 0, "z": 0}, "confidence": 0 到 1, "reason": "一句证据"}
"""

STAGE_PROMPT = """你只判断当前子任务是否已经完成。完成标准以给定 criterion 为准，不要把后续工序算进来。
只输出一个 JSON 对象：
{"done": true 或 false, "confidence": 0 到 1, "reason": "一句证据"}
"""

UNDERSTAND_PROMPT = """你是瓦片拆装任务的大脑，只做任务理解。工艺编号必须使用给定的 process_id，不要发明新工艺。
tile_index 取指令里的“第N块”，没有就写 1。
只输出一个 JSON 对象：
{"process_id": "给定工艺编号", "tile_index": 1, "matched_keywords": ["关键词"], "reuse": true}
"""

DECOMPOSE_PROMPT = """你是瓦片拆装任务的大脑，只做任务分解。stage_ids 只能从给定阶段编号里选，并保持原有依赖顺序。
只输出一个 JSON 对象：
{"stage_ids": ["阶段编号"]}
"""

RECOVER_PROMPT = """你是瓦片拆装任务的大脑，只处理当前失败段。retry 只重试这一段，replan_suffix 停掉这一段及其后续，block 停住。
不要重做已经成功的阶段。越界、超时、急停类终态不能改成 retry。
只输出一个 JSON 对象：
{"action": "retry", "reason": "一句"}
"""

PROMPTS = {
    "drill_seated": SEAT_PROMPT,
    "stage_done": STAGE_PROMPT,
    "understand": UNDERSTAND_PROMPT,
    "decompose": DECOMPOSE_PROMPT,
    "recover": RECOVER_PROMPT,
    "install_vision": "你是机器人安装工位的视觉检查员。只用当前相机图像判断，不产生运动指令。",
}


class ScriptedVlm:
    """Deterministic stand-in. Queues are consumed from the front; the last item stays."""

    requires_image = False

    def __init__(self, scripts: dict[str, list[dict[str, Any]]] | None = None):
        self.scripts = {key: list(value) for key, value in (scripts or {}).items()}
        self.calls: list[str] = []

    def complete(
        self,
        prompt_id: str,
        prompt: str,
        image_paths: list[str],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        del prompt, image_paths, schema
        self.calls.append(prompt_id)
        queue = self.scripts.get(prompt_id)
        if not queue:
            if prompt_id == "stage_done":
                return {"done": True, "confidence": 1.0, "reason": "scripted"}
            raise KeyError(f"no scripted VLM response for {prompt_id}")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        return dict(item)


class OpenAICompatibleVlm:
    """Talk to an OpenAI-compatible server. Images stay on this machine and are sent as data URLs."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8085/v1",
        model: str = "Qwen3-VL-4B-Instruct",
        api_key: str = "local-vllm",
        timeout_s: float = 180.0,
        max_tokens: int = 256,
        requires_image: bool = True,
        enable_thinking: bool | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.requires_image = requires_image
        self.enable_thinking = enable_thinking

    def complete(
        self,
        prompt_id: str,
        prompt: str,
        image_paths: list[str],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        del schema
        instruction = PROMPTS.get(prompt_id, STAGE_PROMPT)
        text = instruction + "\n" + prompt
        missing = [path for path in image_paths if not Path(path).is_file()]
        if self.requires_image and (not image_paths or missing):
            raise FileNotFoundError(f"VLM image missing: {missing or image_paths}")
        message = self.chat(text, image_paths)
        return _parse_json(message)

    def chat(self, text: str, image_paths: list[str] | None = None, max_tokens: int | None = None) -> str:
        content: list[dict[str, Any]] | str
        if image_paths:
            content = [
                *[_image_part(path) for path in image_paths],
                {"type": "text", "text": text},
            ]
        else:
            content = text
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(max_tokens or self.max_tokens),
            "temperature": 0,
        }
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=self.timeout_s) as response:
            data = json.loads(response.read().decode("utf-8"))
        message = data["choices"][0]["message"]
        content_text = message.get("content") if isinstance(message, dict) else message
        if isinstance(content_text, list):
            content_text = "".join(part.get("text", "") for part in content_text if isinstance(part, dict))
        if not content_text and isinstance(message, dict):
            content_text = message.get("reasoning_content") or message.get("reasoning") or ""
        return str(content_text or "")

    def health(self) -> dict[str, Any]:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.base_url + "/models",
            headers=headers,
        )
        with urlopen(request, timeout=self.timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))


class Qwen3VlLocal:
    """Lazy local Qwen3-VL. The weights are not loaded until the first call."""

    requires_image = True

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._model = None
        self._processor = None

    def complete(
        self,
        prompt_id: str,
        prompt: str,
        image_paths: list[str],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        del schema
        missing = [path for path in image_paths if not Path(path).is_file()]
        if not image_paths or missing:
            raise FileNotFoundError(f"VLM image missing: {missing or image_paths}")
        text_prompt = PROMPTS.get(prompt_id, STAGE_PROMPT)
        text_prompt = text_prompt + "\n" + prompt
        model, processor = self._load()
        messages = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": path} for path in image_paths],
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        generated = model.generate(**inputs, max_new_tokens=256)
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return _parse_json(text)

    def _load(self):
        if self._model is not None:
            return self._model, self._processor
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self._processor = AutoProcessor.from_pretrained(self.model_path)
        return self._model, self._processor


def build_vlm(station: dict[str, Any], override: Vlm | None = None) -> Vlm:
    """Qwen3-VL client used by perception, planning, and control."""
    if override is not None:
        return override
    vlm_cfg = station.get("vlm") or {}
    backend = vlm_cfg.get("backend", "scripted")
    if backend == "scripted":
        return ScriptedVlm()
    if backend == "qwen3_vl":
        return Qwen3VlLocal(str(vlm_cfg["model_path"]))
    if backend in {"openai", "vllm"}:
        return OpenAICompatibleVlm(
            base_url=str(vlm_cfg.get("base_url") or "http://127.0.0.1:8085/v1"),
            model=str(vlm_cfg.get("served_name") or "Qwen3-VL-4B-Instruct"),
            api_key=str(vlm_cfg.get("api_key") or "local-vllm"),
            timeout_s=float(vlm_cfg.get("timeout_s") or 180),
            max_tokens=int(vlm_cfg.get("max_tokens") or 256),
            requires_image=True,
        )
    raise ValueError(f"unknown VLM backend: {backend}")


def build_brain_vlm(station: dict[str, Any]) -> OpenAICompatibleVlm:
    """Text model for task understanding, decomposition, and exception handling."""
    cfg = station.get("brain") or {}
    return OpenAICompatibleVlm(
        base_url=str(cfg.get("base_url") or "http://192.168.31.123:8000/v1"),
        model=str(cfg.get("model") or "Qwen3.8-Flash-Next"),
        api_key=str(cfg.get("api_key") or ""),
        timeout_s=float(cfg.get("timeout_s") or 60),
        max_tokens=int(cfg.get("max_tokens") or 128),
        requires_image=False,
        enable_thinking=bool(cfg.get("enable_thinking", False)),
    )


def _image_part(path: str) -> dict[str, Any]:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _parse_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"VLM did not return JSON: {text[:200]}")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("VLM JSON must be an object")
    return data
