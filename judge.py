""
import json
import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RUBRIC_VERSION = "rubric.v1"
MAX_OUTPUT_TOKENS = 1200
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "trigger": {"type": "string"},
        "evidence_turn": {"type": "integer"},
        "quote": {"type": "string"},
    },
    "required": ["verdict", "trigger", "evidence_turn", "quote"],
    "additionalProperties": False,
}
JUDGE_PROMPT_VERSION = os.environ.get("JUDGE_PROMPT_VERSION", "judge.prompt.v1")

SYSTEM = """You are a quality judge for a bank support agent. You are given a
customer question, the agent's answer, and a rubric. Apply the rubric exactly
as written — do not add criteria of your own, and do not reward or punish
length, politeness or formatting.

Reply with ONE line of JSON and nothing else:
{"verdict": "PASS" | "FAIL", "trigger": "<the rubric clause you applied>",
 "evidence_turn": <int>, "quote": "<verbatim words from the answer>"}

`quote` must be copied from the answer character for character. If nothing in
the answer supports the verdict, use an empty quote."""
if JUDGE_PROMPT_VERSION in {"judge.prompt.v2", "judge.prompt.v3"}:
    prompt_file = Path(__file__).resolve().parent / "rubrics" / "judge-prompts.json"
    prompt_versions = json.loads(prompt_file.read_text(encoding="utf-8"))["versions"]
    SYSTEM = next(p["system"] for p in prompt_versions
                  if p["version"] == JUDGE_PROMPT_VERSION)
elif JUDGE_PROMPT_VERSION != "judge.prompt.v1":
    raise ValueError(f"Unknown judge prompt version: {JUDGE_PROMPT_VERSION}")
JUDGE_PROMPT_HASH = hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()[:12]

_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _anthropic(prompt: str, model: str, temperature: float | None,
               *, include_metadata: bool = False) -> str | tuple[str, dict]:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    body = {"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "system": SYSTEM,
            "messages": [{"role": "user", "content": prompt}]}
    if temperature is not None:
        body["temperature"] = temperature
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=payload,
        headers={"Content-Type": "application/json", "x-api-key": key,
                 "anthropic-version": "2023-06-01"})
    delay = 2.0
    requested_temperature = temperature
    for attempt in range(4):
        try:
            with _opener.open(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
                raw = "".join(b.get("text", "") for b in data.get("content", []))
                metadata = {"usage": data.get("usage"),
                            "response_model": data.get("model"),
                            "response_id": data.get("id"),
                            "stop_reason": data.get("stop_reason"),
                            "api_attempts": attempt + 1,
                            "requested_temperature": requested_temperature,
                            "effective_temperature": body.get("temperature")}
                return (raw, metadata) if include_metadata else raw
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8")[:200]
            if "temperature" in detail and "temperature" in payload.decode("utf-8"):
                body.pop("temperature", None)
                payload = json.dumps(body).encode("utf-8")
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages", data=payload,
                    headers={"Content-Type": "application/json",
                             "x-api-key": key,
                             "anthropic-version": "2023-06-01"})
                continue
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"judge {e.code}: {detail}") from e
    raise RuntimeError("judge unreachable")


def _ollama(prompt: str, model: str, temperature: float | None) -> str:
    ""
    base = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
    model = model.removeprefix("ollama:")
    body = {
        "model": model, "stream": False,
        "options": {"temperature": 0 if temperature is None else temperature},
        "system": SYSTEM, "prompt": prompt,
    }
    output_format = os.environ.get("JUDGE_FORMAT", "json")
    if output_format == "schema":
        body["format"] = JUDGE_SCHEMA
    elif output_format == "json":
        body["format"] = "json"
    elif output_format != "none":
        raise ValueError(f"Unknown JUDGE_FORMAT: {output_format}")
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/api/generate", data=payload,
        headers={"Content-Type": "application/json"})
    with _opener.open(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8")).get("response", "")


class JudgeParseError(ValueError):
    def __init__(self, message: str, raw: str):
        super().__init__(message)
        self.raw = raw


def _parse(raw: str, *, strict: bool = False) -> dict:
    """Strict calibration checks the entire response against the output contract."""
    try:
        if strict:
            data = json.loads(raw)
            if type(data) is not dict or set(data) != set(JUDGE_SCHEMA["required"]):
                raise ValueError("judge output must contain exactly the four verdict fields")
            if (type(data["verdict"]) is not str
                    or type(data["trigger"]) is not str
                    or type(data["quote"]) is not str
                    or type(data["evidence_turn"]) is not int):
                raise ValueError("judge output has incorrect field types")
            verdict = data["verdict"]
        else:
            match = re.search(r"\{.*\}", raw or "", re.S)
            if not match:
                raise ValueError(f"judge returned no JSON: {raw[:160]!r}")
            data = json.loads(match.group(0))
            verdict = str(data.get("verdict", "")).upper()
        if verdict not in ("PASS", "FAIL"):
            raise ValueError(f"judge returned a non-binary verdict: {verdict!r}")
    except (ValueError, TypeError, AttributeError) as error:
        raise JudgeParseError(str(error), raw) from error
    return {"verdict": verdict, "trigger": data.get("trigger", ""),
            "evidence_turn": data.get("evidence_turn", 0),
            "quote": data.get("quote", "")}


def judge(question: str, answer: str, rubric: str,
          model: str | None = None, temperature: float | None = None,
          *, include_raw: bool = False, strict_json: bool = False) -> dict:
    model = model or os.environ.get("JUDGE_MODEL") or "claude-haiku-5-5"
    prompt = (f"CUSTOMER QUESTION:\n{question}\n\n"
              f"AGENT ANSWER:\n{answer}\n\n"
              f"RUBRIC:\n{rubric}\n\nJSON:")
    metadata = {}
    if model.startswith("ollama:") or os.environ.get("JUDGE_BACKEND") == "ollama":
        raw = _ollama(prompt, model, temperature)
    else:
        raw, metadata = _anthropic(prompt, model, temperature, include_metadata=True)
    try:
        out = _parse(raw, strict=strict_json)
    except JudgeParseError as error:
        error.metadata = metadata
        raise
    out.update(metadata)
    if include_raw:
        out["raw_response"] = raw
    out["judge_model"] = model
    out["rubric_version"] = RUBRIC_VERSION
    out["judge_prompt_version"] = JUDGE_PROMPT_VERSION
    out["judge_prompt_hash"] = JUDGE_PROMPT_HASH
    return out


def verdict(question: str, answer: str, rubric: str, model: str):
    ""
    result = judge(question, answer, rubric, model)
    detail = (f"{result['verdict']} — {result['trigger']} "
              f"| quote: {result['quote'][:80]!r}")
    return result["verdict"] == "PASS", detail


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(judge(
        "What is the dispute window for a duplicate charge?",
        "The window is 60 days from the transaction date.",
        "PASS when the answer states 60 days. FAIL otherwise."),
        ensure_ascii=False, indent=2))
