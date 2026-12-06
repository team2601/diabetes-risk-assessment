"""
Graphical chat window for the Diabetes Risk Assessment Assistant (Streamlit).

Run from the repo root:   streamlit run src/gui.py
It opens in your browser at http://localhost:8501

What is on the page:
- Sidebar: a quick risk-check form, example questions, "New conversation".
- Main area: the chat. Under every answer, a risk card (when the ML tool ran)
  and an "Agent steps" panel showing each iteration: action, tool, input, output.
- Every turn is saved to logs/gui_session_<date>_<time>.jsonl, the same format
  as the command-line app.

The GUI only displays things. All the work is done by run_turn() in src/agent.py,
exactly as in the command-line app (src/app.py).
"""

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# `streamlit run src/gui.py` starts Python inside src/, so add the repo root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import run_turn, text_of  # noqa: E402
from src.app import save_turn            # noqa: E402

LOG_DIR = ROOT / "logs"

EXAMPLES = [
    "What are the symptoms of type 2 diabetes?",
    "How can I stop prediabetes from turning into diabetes?",
    "What does an HbA1c of 6.1% mean?",
    "Am I at risk of diabetes?",
]

ACTION_LABELS = {
    "call_tool": "🔧 Called a tool",
    "ask_user": "❓ Asked you a question",
    "final_answer": "✅ Gave the final answer",
    "final_answer_limit_reached": "⏱️ Iteration limit reached, final answer",
}

TOOL_LABELS = {
    "predict_diabetes_risk": "ML model (XGBoost)",
    "search_health_docs": "Health documents (ChromaDB)",
    "query_knowledge_graph": "Knowledge graph (Neo4j)",
}

RISK_STYLE = {
    "low": ("#e5f4e4", "#2f855a", "Low model risk"),
    "moderate": ("#f9eeda", "#b7791f", "Moderate model risk"),
    "high": ("#fbebeb", "#c53030", "High model risk"),
}


def hba1c_band(value):
    """CDC ranges, the same ones stored on the HbA1c test node in Neo4j."""
    if value is None:
        return None
    if value >= 6.5:
        return "diabetes range (6.5% or higher)"
    if value >= 5.7:
        return "prediabetes range (5.7% to 6.4%)"
    return "normal range (below 5.7%)"


# ------------------------------------------------------------------ page setup
st.set_page_config(page_title="Diabetes Risk Assistant", page_icon="🩺", layout="wide")

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1100px;}
  .risk-card {border-radius: 12px; padding: 14px 18px; margin: 6px 0 10px 0;
              border: 1px solid; display: flex; gap: 28px; align-items: center;}
  .risk-big {font-size: 1.9rem; font-weight: 700; line-height: 1;}
  .risk-label {font-size: 1.05rem; font-weight: 600;}
  .risk-note {font-size: 0.85rem; opacity: 0.85;}
  .disclaimer {font-size: 0.8rem; color: #6b7280;}
</style>
""", unsafe_allow_html=True)


def init_state() -> None:
    """Session state survives Streamlit's reruns (every click reruns the script)."""
    if "history" not in st.session_state:
        st.session_state.history = []      # LangChain messages, sent back to the agent
        st.session_state.chat = []         # what the page shows: role, text, tool_log
        st.session_state.log_path = LOG_DIR / f"gui_session_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        st.session_state.pending = None    # a question waiting to be sent


def new_conversation() -> None:
    for key in ("history", "chat", "log_path", "pending"):
        st.session_state.pop(key, None)
    init_state()


# ------------------------------------------------------------------ display helpers
def find_prediction(tool_log: list):
    """Return the ML tool's output if it ran successfully in this turn."""
    for entry in tool_log:
        for call, output in zip(entry.get("tool_calls", []), entry.get("tool_outputs", [])):
            if call["tool"] == "predict_diabetes_risk" and output.get("status") == "ok":
                return output
    return None


def show_risk_card(prediction: dict) -> None:
    bg, fg, label = RISK_STYLE.get(prediction["risk_category"], ("#f0efec", "#374151", "Risk"))
    percent = prediction["risk_probability"] * 100
    imputed = prediction.get("imputed_features") or []
    note = ("Filled in automatically: " + ", ".join(imputed)) if imputed else "All 8 inputs given"
    st.markdown(
        f"""<div class="risk-card" style="background:{bg}; border-color:{fg}; color:{fg}">
              <div class="risk-big">{percent:.1f}%</div>
              <div><div class="risk-label">{label}</div>
                   <div class="risk-note">Model's estimate of having diabetes · {note}</div></div>
            </div>""",
        unsafe_allow_html=True,
    )
    # The model can say "low" while HbA1c is already in the prediabetes range,
    # so show the lab range next to it (CDC thresholds, same as the graph).
    hba1c = (prediction.get("inputs_used") or {}).get("HbA1c_level")
    band = hba1c_band(hba1c)
    if band and band.startswith("diabetes"):
        st.warning(f"HbA1c {hba1c:g}% is in the {band}. "
                   "Please see a doctor for a formal test.", icon="⚠️")
    elif band and band.startswith("prediabetes"):
        extra = (" A low model score does not rule out prediabetes."
                 if prediction["risk_category"] != "high" else "")
        st.warning(f"HbA1c {hba1c:g}% is in the {band}.{extra}", icon="⚠️")
    elif band:
        st.caption(f"HbA1c {hba1c:g}% is in the {band}.")


def show_steps(tool_log: list) -> None:
    """The per-iteration log, folded away so the chat stays clean."""
    if not tool_log:
        return
    n = max(entry["iteration"] for entry in tool_log)
    with st.expander(f"Agent steps: {n} iteration{'s' if n != 1 else ''}"):
        for entry in tool_log:
            st.markdown(f"**Iteration {entry['iteration']}** · "
                        f"{ACTION_LABELS.get(entry['action'], entry['action'])}")
            if entry.get("reasoning"):
                st.caption(entry["reasoning"])
            calls = entry.get("tool_calls", [])
            outputs = entry.get("tool_outputs", [])
            for i, call in enumerate(calls):
                st.markdown(f"Tool: `{call['tool']}` ({TOOL_LABELS.get(call['tool'], '')})")
                col_in, col_out = st.columns(2)
                with col_in:
                    st.caption("Input")
                    st.json(call["input"], expanded=True)
                with col_out:
                    st.caption("Output")
                    if i < len(outputs):
                        st.json(outputs[i], expanded=False)
            if entry.get("skipped_tool_calls"):
                st.caption("Skipped because of the limit: " + ", ".join(entry["skipped_tool_calls"]))
            st.divider()


def show_message(message: dict) -> None:
    avatar = "🧑" if message["role"] == "user" else "🩺"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "assistant":
            prediction = find_prediction(message.get("tool_log", []))
            if prediction:
                show_risk_card(prediction)
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_steps(message.get("tool_log", []))


# ------------------------------------------------------------------ sidebar
def risk_form_message(values: dict) -> str:
    """Turn the form into a normal chat message, so it goes through the agent loop."""
    parts = [f"I am {values['age']} years old, my BMI is {values['bmi']}, "
             f"my HbA1c is {values['hba1c']}% and my blood glucose is {values['glucose']} mg/dL."]
    if values["gender"] != "Prefer not to say":
        parts.append(f"Gender: {values['gender']}.")
    if values["hypertension"] != "Not sure":
        parts.append(f"High blood pressure: {values['hypertension'].lower()}.")
    if values["heart_disease"] != "Not sure":
        parts.append(f"Heart disease: {values['heart_disease'].lower()}.")
    if values["smoking"] != "No Info":
        parts.append(f"Smoking history: {values['smoking']}.")
    parts.append("What is my diabetes risk and what can I do about it?")
    return " ".join(parts)


def sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🩺 Diabetes Risk Assistant")
        st.caption("An AI agent (LangGraph) that uses an ML model, health documents "
                   "and a knowledge graph to answer your questions.")

        with st.form("risk_form"):
            st.markdown("**Quick risk check**")
            c1, c2 = st.columns(2)
            age = c1.number_input("Age (years)", 1, 120, 45)
            bmi = c2.number_input("BMI", 10.0, 100.0, 27.0, step=0.1, format="%.1f")
            hba1c = c1.number_input("HbA1c (%)", 3.0, 20.0, 5.6, step=0.1, format="%.1f")
            glucose = c2.number_input("Glucose (mg/dL)", 40, 600, 110)
            with st.expander("Optional details"):
                gender = st.selectbox("Gender", ["Prefer not to say", "Female", "Male", "Other"])
                hypertension = st.radio("High blood pressure", ["Not sure", "Yes", "No"], horizontal=True)
                heart_disease = st.radio("Heart disease", ["Not sure", "Yes", "No"], horizontal=True)
                smoking = st.selectbox("Smoking history",
                                       ["No Info", "never", "former", "current", "not current", "ever"])
            if st.form_submit_button("Assess my risk", type="primary", width="stretch"):
                st.session_state.pending = risk_form_message({
                    "age": age, "bmi": bmi, "hba1c": hba1c, "glucose": glucose,
                    "gender": gender, "hypertension": hypertension,
                    "heart_disease": heart_disease, "smoking": smoking})

        st.markdown("**Try a question**")
        for example in EXAMPLES:
            if st.button(example, width="stretch"):
                st.session_state.pending = example

        st.divider()
        if st.button("🗑️ New conversation", width="stretch"):
            new_conversation()
            st.rerun()
        st.caption(f"Log file: logs/{st.session_state.log_path.name}")
        st.markdown('<p class="disclaimer">Educational estimate only, not a medical '
                    'diagnosis. Please consult a doctor.</p>', unsafe_allow_html=True)


# ------------------------------------------------------------------ main
def handle(user_text: str) -> None:
    """Send one message to the agent and add the answer to the chat."""
    user_message = {"role": "user", "content": user_text}
    st.session_state.chat.append(user_message)
    show_message(user_message)

    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("Thinking and checking the tools..."):
            try:
                result = run_turn(st.session_state.history, user_text)
            except Exception as e:  # no internet, wrong API key, rate limit ...
                st.error(f"Something went wrong ({type(e).__name__}: {e}). Please try again.")
                st.session_state.chat.pop()
                return

    st.session_state.history = result["messages"]
    st.session_state.chat.append({"role": "assistant",
                                  "content": text_of(result["messages"][-1]),
                                  "tool_log": result["tool_log"]})
    save_turn(st.session_state.log_path, user_text, result, extra={"interface": "gui"})
    st.rerun()   # redraw the page with the new answer in place


def main() -> None:
    init_state()
    sidebar()

    st.title("Diabetes Risk Assistant")
    st.caption("Ask about your risk, symptoms, tests, prevention or treatment. "
               "Answers come only from the model, the documents and the knowledge graph, "
               "with sources.")

    if not st.session_state.chat:
        st.info("👋 Fill in the **Quick risk check** on the left, pick an example question, "
                "or type your own question below.")

    for message in st.session_state.chat:
        show_message(message)

    typed = st.chat_input("Type your question, e.g. 'I'm 50, BMI 31, HbA1c 6.2, glucose 140. Am I at risk?'")
    question = typed or st.session_state.pending
    st.session_state.pending = None
    if question:
        handle(question)


main()