"""
Stage 4 + 5 - Web interface and feedback loop
=============================================
A minimal Streamlit app that ties the whole system together:

  Stage 4 (UI):
    - Paste a problem description and optional log snippet.
    - Click "Diagnose".
    - See the ranked root cause, confidence, the supporting past tickets
      (expandable to view their full resolution), and suggested steps.

  Stage 5 (feedback loop):
    - "Confirm diagnosis"  -> saves the new ticket + the AI's diagnosis back into
                              data/tickets.json AND embeds it into the vector
                              store, so the system has learned from this case.
    - "Correct diagnosis"  -> you type the actual root cause + steps; that
                              corrected version is what gets saved and embedded.

    Either way, the next similar ticket can now retrieve THIS case. That is what
    turns the tool from a static lookup into a system that compounds over time.

Run:
    streamlit run app.py
(Make sure NVIDIA_API_KEY is set and the vector store is built first.)
"""

import json
import os
from datetime import date

import streamlit as st

from diagnose import diagnose
from embeddings import add_ticket_to_store, build_vector_store

DATA_PATH = os.path.join("data", "tickets.json")
CATEGORIES = [
    "SSO/Auth", "HL7 Integration", "SQL/Database",
    "API/Partner Integration", "TLS/SSL", "General Bug",
]


# ---------------------------------------------------------------------------
# Persistence helpers for the feedback loop
# ---------------------------------------------------------------------------
def _load_tickets():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _next_ticket_id(tickets):
    """Next sequential TKT-#### id based on the current file."""
    nums = []
    for t in tickets:
        try:
            nums.append(int(t["ticket_id"].split("-")[1]))
        except (IndexError, ValueError):
            pass
    return f"TKT-{(max(nums) + 1 if nums else 1):04d}"


def save_learned_ticket(description, logs, root_cause, resolution_steps, category):
    """
    Append a new resolved ticket to tickets.json and embed it into the vector
    store so future searches can retrieve it.
    """
    tickets = _load_tickets()
    new_ticket = {
        "ticket_id": _next_ticket_id(tickets),
        "problem_description": description,
        "log_snippet": logs or "(no logs provided)",
        "root_cause": root_cause,
        "resolution_steps": resolution_steps,
        "category": category,
        "resolved_date": date.today().strftime("%Y-%m-%d"),
    }
    tickets.append(new_ticket)
    with open(DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2, ensure_ascii=False)
    add_ticket_to_store(new_ticket)          # incremental embed - no full rebuild
    return new_ticket["ticket_id"]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Diagnostic Engine", page_icon="🩺", layout="centered")

st.title("🩺 Retrieval-Augmented Diagnostic Engine")
st.caption(
    "Paste a new ticket. The engine finds the most similar resolved cases from "
    "history and proposes an evidence-backed root cause."
)

# Friendly guard rails so the app explains itself if not yet set up.
if not os.path.exists(DATA_PATH):
    st.error("data/tickets.json not found. Run `python generate_dataset.py` first.")
    st.stop()
if not os.environ.get("NVIDIA_API_KEY"):
    st.warning(
        "NVIDIA_API_KEY is not set in this terminal. Set it and restart "
        "`streamlit run app.py`, otherwise the Diagnose button will fail. "
        "Get a free key at https://build.nvidia.com"
    )

with st.form("diagnose_form"):
    description = st.text_area(
        "Problem description",
        height=140,
        placeholder="e.g. Nurses keep getting logged out every ~40 minutes and have to sign in again...",
    )
    logs = st.text_area(
        "Log snippet (optional)",
        height=120,
        placeholder="Paste any relevant log lines here...",
    )
    submitted = st.form_submit_button("Diagnose", type="primary")

if submitted:
    if not description.strip():
        st.error("Please enter a problem description.")
    else:
        with st.spinner("Retrieving similar cases and reasoning..."):
            try:
                result = diagnose(description, logs)
                # Stash in session so the feedback buttons below can use it
                # without re-running the API call on every Streamlit rerun.
                st.session_state["result"] = result
                st.session_state["input_desc"] = description
                st.session_state["input_logs"] = logs
            except Exception as e:
                st.error(f"Diagnosis failed: {e}")
                st.session_state.pop("result", None)


# ---------------------------------------------------------------------------
# Render the most recent result (persists across reruns via session_state)
# ---------------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    conf = str(result.get("confidence", "")).lower()
    conf_color = {"high": "green", "medium": "orange", "low": "red"}.get(conf, "gray")

    st.subheader("Diagnosis")
    st.markdown(f"**Most likely root cause:** {result['root_cause']}")
    st.markdown(
        f"**Confidence:** :{conf_color}[{conf.upper()}]  \n"
        f"<span style='color:gray'>{result.get('confidence_reason','')}</span>",
        unsafe_allow_html=True,
    )

    st.markdown("**Suggested resolution steps:**")
    for i, step in enumerate(result.get("suggested_steps", []), start=1):
        st.markdown(f"{i}. {step}")

    cited = set(result.get("supporting_tickets", []))
    st.markdown("**Supporting past tickets** (cited cases marked ⭐):")
    for r in result.get("retrieved", []):
        star = "⭐ " if r["ticket_id"] in cited else ""
        header = (f"{star}{r['ticket_id']} · {r['category']} · "
                  f"similarity {r['similarity']:.2f}")
        with st.expander(header):
            st.markdown(f"**Problem:** {r['problem_description']}")
            st.code(r["log_snippet"], language="text")
            st.markdown(f"**Confirmed root cause:** {r['root_cause']}")
            st.markdown("**Resolution steps:**")
            for s in r["resolution_steps"]:
                st.markdown(f"- {s}")

    # -----------------------------------------------------------------------
    # Stage 5 - feedback loop
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### Was this diagnosis correct?")
    st.caption(
        "Confirming or correcting saves this ticket into the knowledge base and "
        "embeds it, so future similar tickets can retrieve it."
    )

    # Default the category to the most-similar retrieved ticket's category.
    retrieved = result.get("retrieved", [])
    default_cat = retrieved[0]["category"] if retrieved else CATEGORIES[0]
    default_idx = CATEGORIES.index(default_cat) if default_cat in CATEGORIES else 0

    col1, col2 = st.columns(2)

    with col1:
        if st.button("✅ Confirm diagnosis", use_container_width=True):
            tid = save_learned_ticket(
                description=st.session_state["input_desc"],
                logs=st.session_state["input_logs"],
                root_cause=result["root_cause"],
                resolution_steps=result.get("suggested_steps", []),
                category=default_cat,
            )
            st.success(f"Saved and embedded as {tid}. The system has learned from this case.")

    with col2:
        toggle_correct = st.button("✏️ Correct diagnosis", use_container_width=True)
        if toggle_correct:
            st.session_state["show_correct"] = True

    if st.session_state.get("show_correct"):
        with st.form("correct_form"):
            st.markdown("**Enter the actual resolution:**")
            corrected_cat = st.selectbox("Category", CATEGORIES, index=default_idx)
            corrected_rc = st.text_area(
                "Actual root cause", value=result["root_cause"], height=80
            )
            corrected_steps_text = st.text_area(
                "Actual resolution steps (one per line)",
                value="\n".join(result.get("suggested_steps", [])),
                height=140,
            )
            save_corrected = st.form_submit_button("Save correction", type="primary")
        if save_corrected:
            steps = [s.strip() for s in corrected_steps_text.splitlines() if s.strip()]
            tid = save_learned_ticket(
                description=st.session_state["input_desc"],
                logs=st.session_state["input_logs"],
                root_cause=corrected_rc.strip(),
                resolution_steps=steps,
                category=corrected_cat,
            )
            st.session_state["show_correct"] = False
            st.success(f"Correction saved and embedded as {tid}.")


# ---------------------------------------------------------------------------
# Sidebar - utilities
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Knowledge base")
    try:
        st.metric("Resolved tickets", len(_load_tickets()))
    except Exception:
        st.write("tickets.json not loaded.")
    st.caption("Categories: " + ", ".join(CATEGORIES))
    st.divider()
    if st.button("Rebuild vector store"):
        with st.spinner("Re-embedding all tickets..."):
            n = build_vector_store(rebuild=True)
        st.success(f"Rebuilt vector store with {n} tickets.")
