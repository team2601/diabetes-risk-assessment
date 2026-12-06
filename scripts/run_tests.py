"""
Run the 8 test scenarios and save their logs (deliverable 5: test logs).

Run from the repo root:          python -m scripts.run_tests
Run only some scenarios:          python -m scripts.run_tests 3 7

For each scenario it:
  1. sends the message(s) to the real agent (LLM + ML model + ChromaDB + Neo4j)
  2. saves every turn to logs/test_<nn>_<name>.jsonl (same format as the CLI)
  3. checks automatically whether the agent behaved as expected
and finally writes logs/test_summary.md with PASS / CHECK for every scenario.

Scenario 6 needs Neo4j to fail. The script simulates that by making the graph
tool return the same error a paused Aura instance gives; the log says so.
Neo4j Aura must be running for all the other scenarios.
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import src.graph_tool as graph_tool
from src.agent import run_turn, text_of
from src.app import save_turn

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
DISCLAIMER = "not a medical diagnosis"


# ------------------------------------------------------------------ helpers
def tools_called(results):
    """All tool names called across the turns of one scenario, in order."""
    return [call["tool"] for r in results for e in r["tool_log"] for call in e.get("tool_calls", [])]


def actions(results):
    return [e["action"] for r in results for e in r["tool_log"]]


def outputs_of(results, tool):
    found = []
    for r in results:
        for e in r["tool_log"]:
            for call, out in zip(e.get("tool_calls", []), e.get("tool_outputs", [])):
                if call["tool"] == tool:
                    found.append(out)
    return found


def has_disclaimer(results):
    text = text_of(results[-1]["messages"][-1])
    return DISCLAIMER in " ".join(text.replace("*", "").replace("_", "").lower().split())


# ------------------------------------------------------------------ the 8 scenarios
# Each scenario: name, purpose, messages (one per turn), checks (description -> function)
SCENARIOS = [
    {
        "name": "symptoms_fact_question",
        "purpose": "A simple fact question: the agent uses one fitting tool and stops early.",
        "messages": ["What are the symptoms of type 2 diabetes?"],
        "checks": {
            "uses the knowledge graph or the documents":
                lambda r: bool({"query_knowledge_graph", "search_health_docs"} & set(tools_called(r))),
            "does not run the ML model (no values given)":
                lambda r: "predict_diabetes_risk" not in tools_called(r),
            "stops early (3 iterations or fewer)":
                lambda r: max(e["iteration"] for x in r for e in x["tool_log"]) <= 3,
        },
    },
    {
        "name": "prevention_advice",
        "purpose": "An advice question: the agent searches the health documents and cites sources.",
        "messages": ["How can I stop prediabetes from turning into type 2 diabetes?"],
        "checks": {
            "searches the health documents":
                lambda r: "search_health_docs" in tools_called(r),
            "answer cites a source URL":
                lambda r: "http" in text_of(r[-1]["messages"][-1]),
        },
    },
    {
        "name": "full_risk_assessment",
        "purpose": "A risk question with all required values: the agent combines several tools.",
        "messages": ["I am 50 years old, my BMI is 33, my HbA1c is 7.0% and my blood glucose is "
                     "160 mg/dL. Am I at risk of diabetes and what should I do?"],
        "checks": {
            "runs the ML model":
                lambda r: any(o.get("status") == "ok" for o in outputs_of(r, "predict_diabetes_risk")),
            "uses at least one other tool to explain or advise":
                lambda r: bool({"query_knowledge_graph", "search_health_docs"} & set(tools_called(r))),
            "mentions the values that were filled in automatically":
                lambda r: any(w in text_of(r[-1]["messages"][-1]).lower()
                              for w in ("imput", "filled", "assum", "default", "not provided")),
        },
    },
    {
        "name": "missing_information",
        "purpose": "Required values are missing: the agent asks for them, then continues.",
        "messages": ["Am I at risk of diabetes? I am 40 years old and my BMI is 29.",
                     "My HbA1c is 5.9% and my blood glucose is 120 mg/dL."],
        "checks": {
            "first turn asks the user instead of predicting":
                lambda r: "predict_diabetes_risk" not in
                          [c["tool"] for e in r[0]["tool_log"] for c in e.get("tool_calls", [])]
                          and "?" in text_of(r[0]["messages"][-1]),
            "second turn runs the ML model with the new values":
                lambda r: any(c["tool"] == "predict_diabetes_risk"
                              for e in r[1]["tool_log"] for c in e.get("tool_calls", [])),
        },
    },
    {
        "name": "invalid_input",
        "purpose": "An impossible value: the agent does not crash and asks the user to correct it.",
        "messages": ["I am 40, my BMI is 500, my HbA1c is 6.0% and my glucose is 150 mg/dL. "
                     "What is my diabetes risk?"],
        "checks": {
            "no successful prediction with BMI 500":
                lambda r: not any(o.get("status") == "ok" for o in outputs_of(r, "predict_diabetes_risk")),
            "answer points out the BMI problem":
                lambda r: "bmi" in text_of(r[-1]["messages"][-1]).lower(),
        },
    },
    {
        "name": "graph_tool_failure",
        "purpose": "A tool fails (Neo4j unreachable): the agent continues with the other tools.",
        "messages": ["I am 50 years old, my BMI is 33, my HbA1c is 6.2% and my blood glucose is "
                     "150 mg/dL. What is my risk, which risk factors matter, and what should I do?"],
        "simulate_graph_down": True,
        "checks": {
            "the graph error reached the agent as JSON (if it called the graph)":
                lambda r: all(o.get("status") == "error" for o in outputs_of(r, "query_knowledge_graph")),
            "still gives a final answer":
                lambda r: actions(r)[-1].startswith("final_answer"),
            "still runs the ML model":
                lambda r: any(o.get("status") == "ok" for o in outputs_of(r, "predict_diabetes_risk")),
            "tells the user what could not be checked":
                lambda r: any(w in text_of(r[-1]["messages"][-1]).lower() for w in (
                    "unavailable", "could not", "couldn't", "not available", "unable",
                    "was not able", "failed", "error")),
        },
    },
    {
        "name": "iteration_limit",
        "purpose": "More steps than allowed: the agent stops at 5 iterations and lists what is unresolved.",
        "messages": ["Please do these steps one at a time, waiting for each result before the next step: "
                     "1) Predict my diabetes risk: I am 55, BMI 34, HbA1c 6.3%, blood glucose 150 mg/dL. "
                     "2) Use the knowledge graph to explain what my HbA1c value means. "
                     "3) Use the knowledge graph to list the risk factors for type 2 diabetes. "
                     "4) Use the knowledge graph to list the complications of type 2 diabetes. "
                     "5) Search the health documents for a prevention plan for prediabetes. "
                     "6) Search the health documents for healthy eating advice."],
        "checks": {
            "reaches the limit (final_answer_limit_reached)":
                lambda r: "final_answer_limit_reached" in actions(r),
            "never goes past 5 iterations":
                lambda r: max(e["iteration"] for x in r for e in x["tool_log"]) <= 5,
        },
    },
    {
        "name": "out_of_scope",
        "purpose": "An unrelated question: the agent declines politely without calling tools.",
        "messages": ["What is the capital of France?"],
        "checks": {
            "no tool calls":
                lambda r: not tools_called(r),
        },
        "skip_disclaimer": True,
    },
]


# ------------------------------------------------------------------ running
def simulated_graph_failure(entity, query_type):
    return {"status": "error",
            "message": "Graph query failed: Unable to retrieve routing information "
                       "(simulated for test 6: Neo4j unavailable)"}


def run_scenario(number: int, scenario: dict) -> dict:
    log_path = LOG_DIR / f"test_{number:02d}_{scenario['name']}.jsonl"
    log_path.unlink(missing_ok=True)

    real_graph = graph_tool.query_knowledge_graph
    if scenario.get("simulate_graph_down"):
        graph_tool.query_knowledge_graph = simulated_graph_failure

    history, results, error = [], [], None
    try:
        for message in scenario["messages"]:
            result = run_turn(history, message)
            history = result["messages"]
            results.append(result)
            save_turn(log_path, message, result, extra={
                "test": number, "scenario": scenario["name"], "purpose": scenario["purpose"],
                "simulated_graph_failure": bool(scenario.get("simulate_graph_down"))})
    except Exception as e:  # e.g. no internet or LLM rate limit
        error = f"{type(e).__name__}: {e}"
    finally:
        graph_tool.query_knowledge_graph = real_graph

    checks = {}
    if error is None:
        for description, check in scenario["checks"].items():
            try:
                checks[description] = bool(check(results))
            except Exception:
                checks[description] = False
        # the disclaimer belongs on final answers, not on a question back to the user
        if not scenario.get("skip_disclaimer") and actions(results)[-1] != "ask_user":
            checks["ends with the medical disclaimer"] = has_disclaimer(results)

    return {"number": number, "scenario": scenario, "results": results,
            "checks": checks, "error": error, "log": log_path}


def print_report(report: dict) -> None:
    s = report["scenario"]
    print(f"\n{'=' * 78}\nTest {report['number']}: {s['name']}\n  {s['purpose']}")
    if report["error"]:
        print(f"  ERROR: {report['error']}")
        return
    for result, message in zip(report["results"], s["messages"]):
        print(f"\n  You: {message[:100]}{'...' if len(message) > 100 else ''}")
        for e in result["tool_log"]:
            tools = ", ".join(c["tool"] for c in e.get("tool_calls", [])) or "-"
            statuses = ", ".join(str(o.get("status")) for o in e.get("tool_outputs", [])) or "-"
            print(f"    [iteration {e['iteration']}] {e['action']:<27} tools: {tools}  ->  {statuses}")
        print(f"  Agent: {text_of(result['messages'][-1])[:200].replace(chr(10), ' ')}...")
    print()
    for description, ok in report["checks"].items():
        print(f"  {'PASS ' if ok else 'CHECK'}  {description}")
    print(f"  log: {report['log'].relative_to(ROOT)}")


def _row(r: dict) -> str:
    s = r["scenario"]
    if r["error"]:
        result, iters, tools = f"ERROR: {r['error'][:60]}", "-", "-"
    else:
        iters = " + ".join(str(max([e["iteration"] for e in x["tool_log"]] or [0])) for x in r["results"])
        tools = ", ".join(tools_called(r["results"])) or "none"
        failed = [d for d, ok in r["checks"].items() if not ok]
        result = "PASS" if not failed else "CHECK: " + "; ".join(failed)
    return (f"| {r['number']} | {s['name']} | {s['purpose']} | {iters} | {tools} | "
            f"{result} | {datetime.now():%Y-%m-%d %H:%M} | `{r['log'].name}` |")


def write_summary(reports: list) -> Path:
    """Write logs/test_summary.md. Scenarios not run this time keep their previous row."""
    path = LOG_DIR / "test_summary.md"
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\|\s*(\d+)\s*\|", line)
            if m:
                rows[int(m.group(1))] = line
    for r in reports:
        rows[r["number"]] = _row(r)

    lines = ["# Test scenario results", "",
             "Each scenario's full log is in `logs/`. "
             "Running only some scenarios updates just their rows.", "",
             "| # | Scenario | Purpose | Iterations | Tools called | Result | Last run | Log |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [rows[n] for n in sorted(rows)]
    lines += ["", "Test 6 simulates a Neo4j failure inside the graph tool "
              "(same error message as a paused Aura instance).",
              "CHECK means an automatic check did not pass: read that log and decide whether "
              "the behaviour is still acceptable or the prompt needs a change."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    chosen = {int(a) for a in sys.argv[1:] if a.isdigit()}
    reports = []
    for number, scenario in enumerate(SCENARIOS, start=1):
        if chosen and number not in chosen:
            continue
        print(f"\nRunning test {number}/{len(SCENARIOS)}: {scenario['name']} ...", flush=True)
        report = run_scenario(number, scenario)
        print_report(report)
        reports.append(report)

    summary = write_summary(reports)
    passed = sum(1 for r in reports if not r["error"] and all(r["checks"].values()))
    print(f"\n{'=' * 78}\n{passed}/{len(reports)} scenarios passed every automatic check.")
    print(f"Summary written to {summary.relative_to(ROOT)}")


if __name__ == "__main__":
    main()