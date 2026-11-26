"""One OpenRouter decision in the ordinary 18-claim game; no tournament loop."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

# Keep generated files and optional SDK dependencies inside this directory.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / ".deps"))

from liars_poker.core import GameSpec, hand_display
from liars_poker.env import Env

SPEC = GameSpec(4, 4, 2, ("RankHigh", "Pair", "TwoPair", "Trips"), True)
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
BASE_URL = "https://openrouter.ai/api/v1"


class RequestError(Exception):
    """A configuration, API, or model-response failure safe to show to the user."""


def observation(env: Env) -> dict:
    """An explicit allowlist: never serialize the environment or a UI payload."""
    if env.spec != SPEC or env._done:
        raise RequestError("Expected a live ordinary 18-claim game.")
    seat = env.current_player()
    info = env.infoset_key(seat)
    return {
        "you": seat,
        "hand_sizes": {"P1": 2, "P2": 2},
        "your_cards": [int(card) for card in hand_display(info.hand, SPEC)],
        "history": [
            {"player": f"P{ply % 2 + 1}", "action": env.render_action(action)}
            for ply, action in enumerate(info.history)
        ],
        "legal_actions": [env.render_action(action) for action in env.legal_actions()],
    }


def response_format(legal: list[str]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "action_distribution",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": len(legal),
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string", "enum": legal},
                                "probability": {"type": "number", "minimum": 0, "maximum": 1},
                            },
                            "required": ["action", "probability"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["actions"],
                "additionalProperties": False,
            },
        },
    }


def make_request(state: dict, *, model: str, provider: str | None = None,
                 reasoning_effort: str = "low", max_tokens: int = 8192) -> dict:
    prompt = (HERE / "prompt.md").read_text(encoding="utf-8")
    routing = {"require_parameters": True, "allow_fallbacks": False}
    if provider:
        routing["order"] = [provider]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(state)},
        ],
        "max_tokens": max_tokens,
        "response_format": response_format(state["legal_actions"]),
        "extra_body": {
            "provider": routing,
            "reasoning": {"effort": reasoning_effort, "exclude": False},
        },
    }


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RequestError("The response contains a duplicate JSON key.")
        result[key] = value
    return result


def parse_distribution(content: str, legal: list[str]) -> dict[str, float]:
    try:
        payload = json.loads(content, object_pairs_hook=_unique_keys)
    except (ValueError, TypeError) as exc:
        raise RequestError("The model did not return valid JSON.") from exc
    if not isinstance(payload, dict) or set(payload) != {"actions"}:
        raise RequestError("Expected an object containing only 'actions'.")
    entries = payload["actions"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= len(legal):
        raise RequestError("Expected a nonempty list of legal action probabilities.")
    probabilities = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"action", "probability"}:
            raise RequestError("Each entry must contain only action and probability.")
        action, probability = entry["action"], entry["probability"]
        if not isinstance(action, str) or action not in legal:
            raise RequestError("The model returned an illegal action.")
        if action in probabilities:
            raise RequestError("The model repeated an action.")
        if (isinstance(probability, bool) or not isinstance(probability, (float, int))
                or not 0 < probability <= 1):
            raise RequestError("Probabilities must be finite numbers greater than 0 and at most 1.")
        probabilities[action] = float(probability)
    total = math.fsum(probabilities.values())
    if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-4):
        raise RequestError("Probabilities must sum to 1 (rounding tolerance: 0.0001).")
    # Correct only tiny rounding error, never arbitrary weights or missing mass.
    return {action: probability / total for action, probability in probabilities.items()}


def sample_action(probabilities: dict[str, float], rng: random.Random) -> str:
    return rng.choices(list(probabilities), weights=list(probabilities.values()), k=1)[0]


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and (HERE / ".env").exists():
        for line in (HERE / ".env").read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() == "OPENROUTER_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise RequestError(
            "No OpenRouter key found. Create one at https://openrouter.ai/keys, then run "
            "llm_benchmarking/setup_key.py to save it locally. No Windows variable is needed."
        )
    return key


def create_client():
    key = load_api_key()
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RequestError("Install llm_benchmarking/requirements.txt into llm_benchmarking/.deps first.") from exc
    return OpenAI(api_key=key, base_url=BASE_URL, timeout=90, max_retries=0)


class RequestLog:
    """One directory per attempt, persisted before the network call; no auth headers."""

    def __init__(self, request: dict, sample_seed: int, secret: str):
        self.secret = secret
        now = datetime.now(timezone.utc)
        self.path = HERE / ".local" / "requests" / (now.strftime("%Y%m%dT%H%M%S.%fZ_") + uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        self.started = time.perf_counter()
        wire_request = dict(request)
        wire_request.update(wire_request.pop("extra_body", {}))
        self.write("request.json", wire_request)
        self.metadata = {
            "utc": now.isoformat(), "status": "started", "sample_seed": sample_seed,
            "endpoint": BASE_URL + "/chat/completions",
            "spec": SPEC.to_dict(),
            "prompt_sha256": hashlib.sha256(request["messages"][0]["content"].encode()).hexdigest(),
        }
        self.write("metadata.json", self.metadata)

    def text(self, filename: str, content: str):
        # A provider could echo a credential in an error body. Never retain it.
        if self.secret:
            content = content.replace(self.secret, "[REDACTED_API_KEY]")
        (self.path / filename).write_text(content, encoding="utf-8")

    def write(self, filename: str, payload):
        self.text(filename, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    def response(self, response):
        self.metadata["http_status"] = response.status_code
        self.metadata["elapsed_seconds"] = time.perf_counter() - self.started
        self.text("response.txt", response.text)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if payload is not None:
            self.write("response.json", payload)
            parts = []
            for choice in payload.get("choices", []) if isinstance(payload, dict) else []:
                message = choice.get("message") or {}
                if isinstance(message.get("reasoning"), str) and message["reasoning"]:
                    parts.append(message["reasoning"])
                for detail in message.get("reasoning_details") or []:
                    for field in ("text", "summary"):
                        value = detail.get(field)
                        if isinstance(value, str) and value and value not in parts:
                            parts.append(value)
            if parts:
                self.text("reasoning.txt", "\n\n".join(parts) + "\n")
        self.write("metadata.json", self.metadata)

    def finish(self, status: str, **fields):
        self.metadata.update(status=status, elapsed_seconds=time.perf_counter() - self.started, **fields)
        self.write("metadata.json", self.metadata)


def request_distribution(client, request: dict, legal: list[str], log: RequestLog | None = None) -> dict:
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    started = time.perf_counter()
    try:
        raw = client.chat.completions.with_raw_response.create(**request)
        if log:
            log.response(raw.http_response)
        reply = raw.parse()
    except APITimeoutError as exc:
        raise RequestError("OpenRouter timed out. No action was selected; the request was not retried.") from exc
    except APIConnectionError as exc:
        raise RequestError("Could not connect to OpenRouter. Check network access.") from exc
    except APIStatusError as exc:
        if log:
            log.response(exc.response)
        hints = {
            400: "Check the model/provider's support for structured output and reasoning settings.",
            401: "Check OPENROUTER_API_KEY; create a key at https://openrouter.ai/keys.",
            402: "The OpenRouter account needs credits.",
            403: "The account or provider does not permit this request.",
            404: "Check the model slug and provider endpoint.",
            429: "Rate limited. Retry later.",
        }
        # Do not print raw HTTP bodies, headers, or exception representations.
        raise RequestError(f"OpenRouter HTTP {exc.status_code}. "
                           + hints.get(exc.status_code, "Provider failure; try again later.")) from exc
    if not reply.choices:
        raise RequestError("OpenRouter returned no completion choices.")
    choice = reply.choices[0]
    if choice.finish_reason != "stop":
        raise RequestError(f"No complete action: finish_reason={choice.finish_reason}. "
                           "If it is 'length', increase --max-tokens or reduce reasoning effort.")
    if choice.message.refusal:
        raise RequestError("The model refused the request; no action was selected.")
    probabilities = parse_distribution(choice.message.content, legal)
    return {
        "response_id": reply.id,
        "response_model": reply.model,
        "provider": (reply.model_extra or {}).get("provider"),
        "finish_reason": choice.finish_reason,
        "elapsed_seconds": time.perf_counter() - started,
        "usage": reply.usage.model_dump() if reply.usage else None,
        "content": choice.message.content,
        "reasoning": (choice.message.model_extra or {}).get("reasoning"),
        "reasoning_details": (choice.message.model_extra or {}).get("reasoning_details"),
        "probabilities": probabilities,
    }


def demo_env() -> Env:
    env = Env(SPEC, seed=7)
    env.reset(seed=7)
    env.step(env.parse_action("Pair:4"))
    return env


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model slug")
    parser.add_argument("--provider", help="Optional exact OpenRouter provider endpoint slug")
    parser.add_argument("--reasoning-effort", default="low",
                        choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-tokens", type=int, default=8192, help="Includes reasoning tokens")
    parser.add_argument("--sample-seed", type=int, default=123, help="Local action sampling only")
    parser.add_argument("--dry-run", action="store_true", help="Show the request without using the API")
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    log = None
    try:
        env = demo_env()
        state = observation(env)
        request = make_request(state, model=args.model, provider=args.provider,
                               reasoning_effort=args.reasoning_effort, max_tokens=args.max_tokens)
        if args.dry_run:
            print(json.dumps(request, indent=2))
            return 0
        with create_client() as client:
            log = RequestLog(request, args.sample_seed, client.api_key)
            result = request_distribution(client, request, state["legal_actions"], log)
        action = sample_action(result["probabilities"], random.Random(args.sample_seed))
        outcome = env.step(env.parse_action(action, env.legal_actions()))
        record = {
            **result,
            "sample_seed": args.sample_seed,
            "sampled_action": action,
            "terminal": outcome["terminal"],
            "winner": outcome["winner"],
        }
        log.write("result.json", record)
        log.finish("completed")
        print(json.dumps({"model": result["response_model"], "provider": result["provider"],
                          "probabilities": result["probabilities"], "sampled_action": action,
                          "terminal": outcome["terminal"], "winner": outcome["winner"],
                          "usage": result["usage"], "record_directory": str(log.path),
                          "readable_reasoning_saved": (log.path / "reasoning.txt").exists()}, indent=2))
        return 0
    except (RequestError, OSError) as exc:
        if log:
            log.finish("error", error=str(exc))
            print(f"Saved attempt: {log.path}", file=sys.stderr)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except BaseException as exc:
        if log:
            log.finish("interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error",
                       error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
