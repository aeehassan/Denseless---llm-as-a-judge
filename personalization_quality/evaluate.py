"""
personalization_quality/evaluate.py
-------------------------------------
LLM-as-a-Judge evaluation for the Personalization Quality metric.

Inputs (all from eval_dataset.json):
  - student_question
  - ltm_memories
  - qa_output

Output: results.json in this folder.
"""

import json
import os
import time
from pathlib import Path

import httpx
import openai
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATASET = BASE_DIR.parent / "data" / "eval_dataset.json"
RESULTS = BASE_DIR / "results.json"

# ── Retry configuration ───────────────────────────────────────────────────────
MAX_ATTEMPTS = 5  # 1 original attempt + 4 retries
RETRY_DELAY = 15  # seconds to wait between attempts

# ── API key ────────────────────────────────────────────────────────────────────
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("API_KEY")

# ── Model ────────────────────────────────────────────────────────────────────
llm = ChatOpenAI(
    model="gpt-4.1",
    temperature=0,
    api_key=api_key,
)

# ── Prompts ──────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert evaluator for an AI-powered study assistant.
Your task is to assess whether the system's response meaningfully reflects \
what the system knows about the student through their long-term memory (LTM) \
profile, rather than treating them as a generic learner.

LTM memories are plain-text insights about the student derived from past \
interactions — for example, topics they struggle with, their learning \
preferences, or concepts they have previously misunderstood.

You will be given:
- STUDENT QUESTION: the question the student asked the system
- LTM MEMORIES: the student's long-term memory profile as a list of insights
- SYSTEM RESPONSE: the answer the system produced

Before evaluating, identify which LTM insights are directly relevant to the \
student's question. An insight is relevant only if it naturally applies to \
answering that specific question — not simply because it exists in the \
student's profile. The system is not expected to use all LTM insights in \
every response, only those that are pertinent to what is being asked. \
Do not penalise the system for not inserting an insight that the question \
did not call for.

Evaluate the system response against the following criteria.
ALL criteria must pass for a Good verdict.

CRITERIA:
1. The response draws on at least one LTM insight that is relevant to \
the question asked
2. The response does not treat the student as a generic learner when \
the LTM contains context that is directly relevant to the question

Do NOT factor response length into your verdict. A concise response \
that meets all criteria must be rated Good. A lengthy response that \
fails any criterion must be rated Bad.

INSTRUCTIONS:
First, read the LTM memories carefully and identify which, if any, are \
directly relevant to the student's question. Then reason through the \
response against each criterion in 2-3 sentences. Consider each criterion \
separately and explicitly. Then deliver your verdict.

Respond only in the following JSON format:
{"reasoning": "...", "verdict": "Good" or "Bad"}"""


def build_user_turn(pair: dict) -> str:
    memories = pair.get("ltm_memories", [])
    formatted_memories = "\n".join(f"- {m}" for m in memories)
    return (
        f"STUDENT QUESTION:\n{pair['student_question']}\n\n"
        f"LTM MEMORIES:\n{formatted_memories}\n\n"
        f"SYSTEM RESPONSE:\n{pair['qa_output']}"
    )


def evaluate_pair(pair: dict) -> dict:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_user_turn(pair)),
    ]

    # ── Retry loop ────────────────────────────────────────────────────────────
    # Wraps only the API call. On a network-related error, the same pair is
    # retried up to MAX_ATTEMPTS times with a RETRY_DELAY second wait between
    # each attempt, giving time to reconfigure the network if needed.
    # JSON parse errors are not retried — they are not network issues.
    raw = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = llm.invoke(messages)
            raw = response.content.strip()
            # API call succeeded — exit the retry loop
            break

        except (
            openai.APIConnectionError,
            openai.APITimeoutError,
            httpx.ConnectError,
            httpx.ReadTimeout,
            httpx.NetworkError,
            ConnectionError,
            TimeoutError,
        ) as e:
            if attempt < MAX_ATTEMPTS:
                # Network disruption — warn and wait before retrying
                print(
                    f"    [Network error] Pair {pair['pair_id']} — "
                    f"attempt {attempt}/{MAX_ATTEMPTS}. "
                    f"Retrying in {RETRY_DELAY}s... ({type(e).__name__})"
                )
                time.sleep(RETRY_DELAY)
            else:
                # All retries exhausted — log as NETWORK_ERROR and move on
                # so the rest of the dataset is not blocked
                print(
                    f"    [Network error] Pair {pair['pair_id']} — "
                    f"all {MAX_ATTEMPTS} attempts failed. Logging as NETWORK_ERROR."
                )
                return {
                    "pair_id": pair["pair_id"],
                    "verdict": "NETWORK_ERROR",
                    "reasoning": f"Failed after {MAX_ATTEMPTS} attempts: {type(e).__name__}",
                }
    # ── End retry loop ────────────────────────────────────────────────────────

    # Parse the JSON response from the judge
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # Not a network issue — the model returned something unparseable
        parsed = {"reasoning": raw, "verdict": "PARSE_ERROR"}

    return {
        "pair_id": pair["pair_id"],
        "verdict": parsed.get("verdict", "PARSE_ERROR"),
        "reasoning": parsed.get("reasoning", ""),
    }


def main():
    with open(DATASET, encoding="utf-8") as f:
        dataset = json.load(f)

    pairs = dataset.get("personalization_quality", [])
    if not pairs:
        raise ValueError("No personalization_quality pairs found in dataset.")

    results = []
    for i, pair in enumerate(pairs, 1):
        print(f"  Evaluating pair {i}/{len(pairs)}: {pair['pair_id']}")
        result = evaluate_pair(pair)
        results.append(result)
        print(f"    → {result['verdict']}")

    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    good = sum(1 for r in results if r["verdict"] == "Good")
    bad = sum(1 for r in results if r["verdict"] == "Bad")
    parse_e = sum(1 for r in results if r["verdict"] == "PARSE_ERROR")
    net_e = sum(1 for r in results if r["verdict"] == "NETWORK_ERROR")

    print(
        f"\nDone. Good: {good} | Bad: {bad} | "
        f"Parse errors: {parse_e} | Network errors: {net_e}"
    )
    print(f"Results written to: {RESULTS}")


if __name__ == "__main__":
    main()
