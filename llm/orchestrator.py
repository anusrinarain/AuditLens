"""
llm/orchestrator.py
--------------------
Multi-LLM inference orchestration for AuditLens.

Supported models (all via Ollama — local, no API keys):
  - qwen2.5:72b        (primary — highest quality)
  - llama3.3:70b       (secondary — strong reasoning)
  - deepseek-r1:70b    (tertiary — chain-of-thought, think tags stripped)
  - mistral:latest     (fast baseline)
  - qwen2.5:14b        (fast, good structured output)
  - llama3.1:8b        (lightest, fastest)

All models receive the SAME prompt simultaneously via ThreadPoolExecutor.
Ollama queues requests internally — threads wait their turn.
DeepSeek R1 <think> tags are stripped before JSON parsing.
Timeouts scale by model size — 70B/72B get 900s, smaller get 300s.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, Future

import requests

from config.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_MODELS,
    LLM_TEMPERATURE,
    LLM_NUM_PREDICT,
)
from utils.helpers import get_logger, repair_and_parse_json

logger = get_logger("auditlens.llm")


# ── Model capability registry ──────────────────────────────────────────────────

def _get_timeout(model: str) -> int:
    """
    Return per-model timeout in seconds.
    70B/72B models running sequentially in Ollama can take 10+ minutes each.
    With 6 models in parallel the last one may wait ~50 min in queue worst case
    so we set 900s (15 min) and let Ollama manage the queue.
    """
    name = model.lower()
    if any(x in name for x in ("70b", "72b", "r1")):
        return 20000
    return 5000


def _strip_think_tags(text: str) -> str:
    """
    Remove DeepSeek R1 and similar chain-of-thought blocks.
    R1 wraps its reasoning in <think>...</think> before the JSON answer.
    Stripping these exposes the clean JSON for repair_and_parse_json.
    """
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL)
    return text.strip()


# ── Single model call ──────────────────────────────────────────────────────────

def call_ollama(model: str, prompt: str) -> dict:
    """
    Call a single Ollama model and return its raw parsed response.

    Returns:
        {
          "model":    model name,
          "findings": list of finding dicts (empty if parse failed),
          "raw":      raw response string,
          "latency":  seconds taken,
          "error":    error message if failed (else None),
        }
    """
    start   = time.perf_counter()
    timeout = _get_timeout(model)
    result  = {
        "model":    model,
        "findings": [],
        "raw":      "",
        "latency":  0.0,
        "error":    None,
    }

    try:
        logger.info(f"Calling model: {model} (timeout={timeout}s)")

        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model":   model,
                "prompt":  prompt,
                "stream":  False,
                "options": {
                    "temperature":    LLM_TEMPERATURE,
                    "num_predict":    LLM_NUM_PREDICT,
                    "repeat_penalty": 1.1,
                },
            },
            timeout=timeout,
        )
        response.raise_for_status()

        raw = response.json().get("response", "")
        result["raw"] = raw

        # Strip DeepSeek R1 / chain-of-thought think tags before parsing
        cleaned_raw = _strip_think_tags(raw)

        # Parse JSON from model output
        parsed = repair_and_parse_json(cleaned_raw)

        if parsed is None:
            result["error"] = "JSON parse failed after all repair strategies"
            logger.warning(f"{model}: JSON parse failed")
        elif isinstance(parsed, list):
            result["findings"] = parsed
        elif isinstance(parsed, dict):
            # Some models wrap the array in a dict — unwrap
            for key in ("findings", "results", "audit", "output"):
                if key in parsed and isinstance(parsed[key], list):
                    result["findings"] = parsed[key]
                    break
            if not result["findings"]:
                result["findings"] = [parsed]

        logger.info(
            f"{model}: {len(result['findings'])} findings parsed "
            f"in {time.perf_counter() - start:.1f}s"
        )

    except requests.exceptions.ConnectionError:
        result["error"] = f"Cannot connect to Ollama at {OLLAMA_BASE_URL}"
        logger.error(f"{model}: Ollama connection failed")
    except requests.exceptions.Timeout:
        result["error"] = f"Model {model} timed out after {timeout}s"
        logger.error(f"{model}: request timed out after {timeout}s")
    except Exception as e:
        result["error"] = str(e)
        logger.error(f"{model}: unexpected error — {e}")

    result["latency"] = round(time.perf_counter() - start, 2)
    return result


# ── Parallel orchestration ─────────────────────────────────────────────────────

def run_parallel_inference(
    prompt: str,
    models: list[str] | None = None,
) -> list[dict]:
    """
    Run all configured Ollama models in parallel using ThreadPoolExecutor.

    All models receive the same prompt. Ollama serialises GPU access internally
    so threads wait in queue — parallelism here means non-blocking collection
    of results, not simultaneous GPU execution.

    Args:
        prompt : the assembled audit prompt string
        models : list of model names (defaults to OLLAMA_MODELS from config)

    Returns:
        list of model result dicts, one per model call
        Each result: { model, findings, raw, latency, error }
    """
    if models is None:
        models = OLLAMA_MODELS

    logger.info(f"Running parallel inference on {len(models)} models: {models}")
    start = time.perf_counter()

    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        future_to_model: dict[Future, str] = {
            executor.submit(call_ollama, model, prompt): model
            for model in models
        }

        for future in as_completed(future_to_model):
            model = future_to_model[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                logger.error(f"Future for {model} raised: {e}")
                results.append({
                    "model":    model,
                    "findings": [],
                    "raw":      "",
                    "latency":  0.0,
                    "error":    str(e),
                })

    total      = round(time.perf_counter() - start, 2)
    successful = [r for r in results if not r["error"] and r["findings"]]
    failed     = [r for r in results if r["error"]]

    logger.info(
        f"Parallel inference complete — {len(successful)}/{len(models)} succeeded, "
        f"{len(failed)} failed in {total}s"
    )
    if failed:
        for r in failed:
            logger.warning(f"  Failed: {r['model']} — {r['error']}")

    return results