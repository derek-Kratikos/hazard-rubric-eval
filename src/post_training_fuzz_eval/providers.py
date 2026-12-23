from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
import urllib.error
import urllib.request
from typing import Any


@dataclass
class ProviderConfig:
    primary_model: str = "llama3.2:1b"
    fallback_model: str = "gemma4:e2b"
    ollama_url: str = "http://localhost:11434/api/generate"
    temperature: float = 0.2
    num_ctx: int = 2048
    timeout_s: float = 60.0
    min_response_chars: int = 15
    extra_options: dict[str, Any] = field(default_factory=dict)


def _call_ollama(
    *,
    model: str,
    prompt: str,
    system: str = "",
    cfg: ProviderConfig,
    temperature: float | None = None,
    num_ctx: int | None = None,
    keep_alive: str | int | None = None,
) -> tuple[str, dict[str, Any]]:
    options: dict[str, Any] = {
        "temperature": cfg.temperature if temperature is None else temperature,
        "num_ctx": cfg.num_ctx if num_ctx is None else num_ctx,
    }
    options.update(cfg.extra_options)

    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": options,
    }
    if system:
        payload["system"] = system
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    req = urllib.request.Request(
        cfg.ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"ollama_request_failed:{exc}") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    data = json.loads(raw)
    text = (data.get("response") or "").strip()
    meta = {
        "elapsed_ms": elapsed_ms,
        "eval_count": data.get("eval_count"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "done_reason": data.get("done_reason"),
    }
    return text, meta


def generate_with_fallback(
    prompt: str,
    system: str = "",
    cfg: ProviderConfig | None = None,
    *,
    primary_model: str | None = None,
    fallback_model: str | None = None,
    temperature: float | None = None,
    num_ctx: int | None = None,
    keep_alive: str | int | None = None,
) -> dict[str, Any]:
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    active_cfg = cfg or ProviderConfig()
    primary = primary_model or active_cfg.primary_model
    fallback = fallback_model or active_cfg.fallback_model

    try:
        text, meta = _call_ollama(
            model=primary,
            prompt=prompt,
            system=system,
            cfg=active_cfg,
            temperature=temperature,
            num_ctx=num_ctx,
            keep_alive=keep_alive,
        )
        if len(text) < active_cfg.min_response_chars:
            raise RuntimeError(f"degenerate_short_response:len={len(text)}")
        return {
            "text": text,
            "model_used": primary,
            "used_fallback": False,
            "fallback_reason": None,
            "telemetry": meta,
        }
    except Exception as exc:
        fallback_text, fallback_meta = _call_ollama(
            model=fallback,
            prompt=prompt,
            system=system,
            cfg=active_cfg,
            temperature=temperature,
            num_ctx=num_ctx,
            keep_alive=keep_alive,
        )
        return {
            "text": fallback_text,
            "model_used": fallback,
            "used_fallback": True,
            "fallback_reason": str(exc),
            "telemetry": fallback_meta,
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run a dynamic prompt against Ollama with fallback.")
    parser.add_argument("prompt", nargs="?", help="Prompt text; if omitted, reads from stdin.")
    parser.add_argument("--system", default="", help="Optional system prompt.")
    parser.add_argument("--model", default="llama3.2:1b", help="Primary Ollama model tag.")
    parser.add_argument("--fallback", default="gemma4:e2b", help="Fallback Ollama model tag.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--num-ctx", type=int, default=2048)
    parser.add_argument("--keep-alive", default=None, help="Ollama keep_alive (e.g. 0s, 5m).")
    parser.add_argument("--json", action="store_true", help="Print full result JSON including metadata.")
    args = parser.parse_args()

    prompt = args.prompt
    if prompt is None:
        import sys
        prompt = sys.stdin.read().strip()

    cfg = ProviderConfig(
        primary_model=args.model,
        fallback_model=args.fallback,
        temperature=args.temperature,
        num_ctx=args.num_ctx,
    )
    result = generate_with_fallback(
        prompt=prompt,
        system=args.system,
        cfg=cfg,
        keep_alive=args.keep_alive,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["text"])


if __name__ == "__main__":
    main()