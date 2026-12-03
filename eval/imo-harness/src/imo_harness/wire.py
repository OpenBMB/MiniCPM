"""Chat Completions JSON/SSE response parsing."""

import json


def response_parts(value):
    if not isinstance(value, dict):
        return "", "", None, {}, None
    choices = value.get("choices") or []
    if choices:
        c = choices[0]
        m = c.get("message", {})
        return (
            m.get("content") or "",
            m.get("reasoning_content") or m.get("reasoning") or "",
            c.get("finish_reason"),
            value.get("usage", {}),
            value.get("id"),
        )
    return "", "", None, value.get("usage", {}), value.get("id")


def stream_parts(path):
    text, reasoning, meta = [], [], {}
    with path.open("rb") as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                meta["done"] = True
                continue
            try:
                item = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(item, dict):
                continue
            if item.get("mock"):
                meta["mock"] = True
            if item.get("id"):
                meta["id"] = item["id"]
            if item.get("usage"):
                meta["usage"] = item["usage"]
            for choice in item.get("choices") or []:
                delta = choice.get("delta", {})
                if delta.get("content"):
                    text.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                if choice.get("finish_reason"):
                    meta["finish_reason"] = choice["finish_reason"]
    return "".join(text), "".join(reasoning), meta
