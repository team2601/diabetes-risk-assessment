"""
Command-line chat interface for the Diabetes Risk Assessment Assistant.

Run from the repo root:   python -m src.app

- Keeps the conversation between turns, so the agent can ask a question
  (for example "What is your HbA1c?") and continue after your reply.
- Prints every iteration: number, action, tool, input and output.
- Saves every turn to logs/session_<date>_<time>.jsonl.
- Commands:  quit / exit = leave,  new = start a new conversation.
"""

import json
from datetime import datetime
from pathlib import Path

from src.agent import run_turn, text_of

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"


# ------------------------------------------------------------------ printing
def print_iterations(tool_log: list) -> None:
    """Show what the agent did in this turn, one block per iteration."""
    for entry in tool_log:
        print(f"\n  [iteration {entry['iteration']}] action = {entry['action']}")
        if entry.get("reasoning"):
            print(f"      reasoning = {entry['reasoning'][:200]}")
        for call in entry.get("tool_calls", []):
            print(f"      tool      = {call['tool']}")
            print(f"      input     = {json.dumps(call['input'], ensure_ascii=False)}")
        for output in entry.get("tool_outputs", []):
            print(f"      output    = {json.dumps(output, ensure_ascii=False)[:300]}")
        if entry.get("skipped_tool_calls"):
            print(f"      skipped   = {entry['skipped_tool_calls']}")


# ------------------------------------------------------------------ logging
def save_turn(log_path: Path, user_text: str, result: dict, extra: dict | None = None) -> None:
    """Append one turn (question, every iteration, final answer) as one JSON line."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "user": user_text,
        "iterations_used": result.get("iterations", 0),
        "iterations": result.get("tool_log", []),
        "final_answer": text_of(result["messages"][-1]) if result.get("messages") else "",
    }
    if extra:
        record.update(extra)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------------ main loop
def main() -> None:
    log_path = LOG_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    history = []

    print("=" * 70)
    print(" Diabetes Risk Assessment Assistant  (educational only, not a diagnosis)")
    print(" Type your question. Commands: 'new' = new conversation, 'quit' = exit")
    print("=" * 70)

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_text:
            continue
        if user_text.lower() in {"quit", "exit"}:
            break
        if user_text.lower() == "new":
            history = []
            print("Started a new conversation.")
            continue

        try:
            result = run_turn(history, user_text)
        except Exception as e:  # e.g. no internet, invalid API key, LLM rate limit
            print(f"\nAssistant: Sorry, something went wrong ({type(e).__name__}: {e}). "
                  f"Please try again.")
            continue

        history = result["messages"]
        print_iterations(result["tool_log"])
        print(f"\nAssistant: {text_of(history[-1])}")
        save_turn(log_path, user_text, result)

    if log_path.exists():
        print(f"\nConversation log saved to {log_path}")
    print("Goodbye.")


if __name__ == "__main__":
    main()