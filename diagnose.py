"""
Stage 3 - Diagnostic reasoning agent (Retrieval-Augmented)
==========================================================
This is the "RAG" core. Given a NEW ticket (description + optional logs):

    1. RETRIEVE  - find the 5 most similar past tickets (Stage 2 vector search).
    2. AUGMENT   - build a prompt containing the new ticket plus the retrieved
                   cases (their problem, root cause, resolution).
    3. GENERATE  - ask an LLM to produce a single best root-cause hypothesis,
                   a confidence level, citations to the supporting past tickets,
                   and resolution steps adapted to THIS ticket.

The model only reasons over evidence we hand it (the retrieved past cases), so
its conclusions are grounded in your real resolution history rather than
guessed from thin air. That is the whole point of retrieval-augmentation.

------------------------------------------------------------------------------
LLM PROVIDER: NVIDIA NIM (NVIDIA API Catalog)
------------------------------------------------------------------------------
NVIDIA NIM exposes an OpenAI-COMPATIBLE endpoint, so we use the standard
`openai` Python client and just point it at NVIDIA's base URL. Nothing else
about the OpenAI client changes.

    Base URL : https://integrate.api.nvidia.com/v1
    Auth     : an NVIDIA API key (starts with "nvapi-"), from build.nvidia.com
    Model    : default meta/llama-3.3-70b-instruct (override with NIM_MODEL env var)

Requirements:
    - pip install openai
    - Get a free key at https://build.nvidia.com (1,000 free inference credits).
    - Set your key first:
        mac/linux:        export NVIDIA_API_KEY=nvapi-...
        windows (cmd):    set NVIDIA_API_KEY=nvapi-...
        windows (psh):    $env:NVIDIA_API_KEY="nvapi-..."
    - The vector store must already be built (run embeddings.py once).

Run a quick self-test (makes ONE live API call):
    python diagnose.py
"""

import json
import os

from embeddings import search_similar_tickets

# --- NVIDIA NIM configuration -------------------------------------------------
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
# Default model. Override at runtime with:  set NIM_MODEL=meta/llama-3.1-70b-instruct
MODEL = os.environ.get("NIM_MODEL", "meta/llama-3.3-70b-instruct")
MAX_TOKENS = 1200
TEMPERATURE = 0.2  # low -> consistent, focused diagnoses


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a senior technical support analyst for a healthcare software "
    "platform (long-term care / EHR). You diagnose support tickets by reasoning "
    "ONLY over the evidence provided: the new ticket and a set of similar, "
    "already-resolved past tickets retrieved from the team's history. "
    "Do not invent past tickets or cite cases that were not provided. "
    "If the retrieved cases do not strongly match the new ticket, say so and "
    "lower your confidence accordingly. "
    "Always respond with a single valid JSON object and nothing else."
)


def _format_retrieved(similar_tickets):
    """Render the retrieved past tickets into a readable evidence block."""
    blocks = []
    for i, t in enumerate(similar_tickets, start=1):
        steps = "\n".join(f"      {s}" for s in t["resolution_steps"])
        blocks.append(
            f"--- Past case #{i} | {t['ticket_id']} "
            f"| category: {t['category']} "
            f"| similarity: {t['similarity']:.2f} ---\n"
            f"  Problem: {t['problem_description']}\n"
            f"  Logs: {t['log_snippet']}\n"
            f"  Confirmed root cause: {t['root_cause']}\n"
            f"  Resolution steps:\n{steps}"
        )
    return "\n\n".join(blocks)


def _build_user_prompt(new_description, new_logs, similar_tickets):
    evidence = _format_retrieved(similar_tickets)
    logs_section = new_logs.strip() if new_logs and new_logs.strip() else "(no logs provided)"
    return f"""A NEW support ticket has come in. Diagnose it using the similar past cases below.

=== NEW TICKET ===
Problem description:
{new_description}

Log snippet:
{logs_section}

=== {len(similar_tickets)} MOST SIMILAR RESOLVED PAST TICKETS (your evidence) ===
{evidence}

=== YOUR TASK ===
Based ONLY on the evidence above, return a diagnosis as a single JSON object with EXACTLY these keys:
  "root_cause":        string - the single most likely root cause of the NEW ticket, one or two sentences.
  "confidence":        string - exactly one of "high", "medium", or "low". Base this on how closely the
                       retrieved cases match the new ticket (high = several close matches agreeing;
                       low = weak or conflicting matches).
  "supporting_tickets": array of strings - the ticket_id(s) from the evidence that most support your
                       hypothesis (e.g. ["TKT-0042","TKT-0108"]). Only cite IDs that appear above.
  "confidence_reason": string - one sentence explaining why you chose that confidence level.
  "suggested_steps":   array of strings - 3 to 5 concrete resolution steps adapted to THIS ticket,
                       drawn from what worked in the supporting cases.

Respond with ONLY the JSON object. No markdown, no code fences, no commentary before or after."""


# ---------------------------------------------------------------------------
# JSON parsing (robust to stray text / code fences)
# ---------------------------------------------------------------------------
def _extract_json(text):
    """Pull the first {...} JSON object out of the model's text response."""
    text = text.strip()
    # Strip code fences if the model added them despite instructions.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    # Find the outermost JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in model response:\n{text}")
    return json.loads(text[start:end + 1])


# ---------------------------------------------------------------------------
# The main entry point
# ---------------------------------------------------------------------------
def diagnose(new_ticket_description, new_ticket_logs="", top_k=5):
    """
    Retrieve similar past tickets and ask the NVIDIA NIM model for a grounded
    diagnosis.

    Returns a dict:
      {
        "root_cause": str,
        "confidence": "high"|"medium"|"low",
        "confidence_reason": str,
        "supporting_tickets": [ticket_id, ...],
        "suggested_steps": [str, ...],
        "retrieved": [ <the similar tickets used as evidence> ]
      }
    """
    if not os.environ.get("NVIDIA_API_KEY"):
        raise RuntimeError(
            "NVIDIA_API_KEY is not set. Get a free key at https://build.nvidia.com, then:\n"
            "  mac/linux:      export NVIDIA_API_KEY=nvapi-...\n"
            "  windows (cmd):  set NVIDIA_API_KEY=nvapi-...\n"
            "  windows (psh):  $env:NVIDIA_API_KEY=\"nvapi-...\""
        )

    # Import here so the rest of the system (and Stage 2 tests) don't require
    # the openai package to be installed.
    from openai import OpenAI

    # 1) RETRIEVE
    query_text = f"{new_ticket_description}\n{new_ticket_logs}".strip()
    similar = search_similar_tickets(query_text, top_k=top_k)

    # 2) AUGMENT
    user_prompt = _build_user_prompt(new_ticket_description, new_ticket_logs, similar)

    # 3) GENERATE - NVIDIA NIM via the OpenAI-compatible client.
    client = OpenAI(
        base_url=NIM_BASE_URL,
        api_key=os.environ["NVIDIA_API_KEY"],
    )
    completion = client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw_text = completion.choices[0].message.content
    result = _extract_json(raw_text)

    # Attach the evidence we used so the UI can show it.
    result["retrieved"] = similar
    return result


# ---------------------------------------------------------------------------
# Self-test (ONE live API call)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"This will make ONE live NVIDIA NIM API call using model: {MODEL}")
    if not os.environ.get("NVIDIA_API_KEY"):
        print("\nNVIDIA_API_KEY is not set - set it first, then re-run. Aborting.")
        raise SystemExit(1)

    # A held-out test ticket that should map to the OAuth-expiry cluster.
    desc = ("Nurses say the system signs them out on its own roughly every "
            "40 minutes and they have to log in again. It started today and "
            "affects everyone on the floor. The message mentions the session "
            "or token being expired.")
    logs = ("2026-06-01 09:14:02 ERROR auth.oauth - access_token expired\n"
            "2026-06-01 09:14:02 WARN auth.refresh - refresh returned 400 invalid_grant")

    result = diagnose(desc, logs)
    print("\n=== DIAGNOSIS ===")
    print("Root cause :", result["root_cause"])
    print("Confidence :", result["confidence"], "-", result.get("confidence_reason", ""))
    print("Cites      :", result["supporting_tickets"])
    print("Steps      :")
    for s in result["suggested_steps"]:
        print("   -", s)
    print("\nEvidence used:")
    for r in result["retrieved"]:
        print(f"   {r['ticket_id']} [{r['similarity']:.2f}] {r['category']}")
