"""
The LangGraph agent.

Graph:   START -> agent --(tool calls, iterations < 5)--> tools -> agent -> ...
                agent --(tool calls, iterations = 5)--> finalize -> END
                agent --(no tool calls)---------------> END

- agent node    : the LLM looks at the conversation + tool results and decides
                  the next action (call tools, ask the user, or answer).
                  Each visit = 1 iteration.
- tools node    : runs the tools the LLM asked for and adds their JSON results
                  to the conversation.
- finalize node : used only when 5 iterations are used up. Answers with what was
                  found and what is still unresolved, without calling more tools.
- route_after_agent : the conditional edge that chooses between the three.

Run a quick test from the repo root:   python -m src.agent
"""

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.config import MAX_ITERATIONS, get_llm
from src.prompts import DISCLAIMER, FINALIZE_PROMPT, SYSTEM_PROMPT
from src.tools import TOOLS, TOOLS_BY_NAME


# ------------------------------------------------------------------ state
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # whole conversation, incl. tool results
    iterations: int                          # LLM decisions made in this user turn
    tool_log: list                           # one log entry per iteration


# ------------------------------------------------------------------ LLM
_llm_with_tools = None


def get_llm_with_tools():
    """Create the LLM once and give it the three tool descriptions."""
    global _llm_with_tools
    if _llm_with_tools is None:
        _llm_with_tools = get_llm().bind_tools(TOOLS)
    return _llm_with_tools


def text_of(message) -> str:
    """Some models return content as a list of parts. Keep only the text parts."""
    content = message.content
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part)
                       for part in content)
    return content or ""


def _normalise(text: str) -> str:
    """Lower case, no markdown stars/underscores, single spaces (for comparisons)."""
    return " ".join(text.replace("*", "").replace("_", "").lower().split())


def has_disclaimer(text: str) -> bool:
    return "not a medical diagnosis" in _normalise(text)


def with_disclaimer(text: str) -> str:
    """Guarantee the safety sentence on every final answer, whatever the LLM wrote."""
    return text if has_disclaimer(text) else f"{text.rstrip()}\n\n{DISCLAIMER}"


def is_question_to_user(text: str) -> bool:
    """A reply with a question and no disclaimer = the agent is asking the user."""
    return "?" in text and not has_disclaimer(text)


# ------------------------------------------------------------------ nodes
def agent_node(state: AgentState) -> dict:
    """One iteration: the LLM chooses the next action."""
    response = get_llm_with_tools().invoke(
        [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])
    iteration = state["iterations"] + 1

    if response.tool_calls:
        action = "call_tool"
    elif is_question_to_user(text_of(response)):
        action = "ask_user"          # e.g. "What is your HbA1c?"
    else:
        action = "final_answer"
        response = AIMessage(content=with_disclaimer(text_of(response)))

    entry = {
        "iteration": iteration,
        "action": action,
        "reasoning": text_of(response)[:300],
        "tool_calls": [{"tool": c["name"], "input": c["args"]} for c in response.tool_calls],
    }
    return {"messages": [response], "iterations": iteration,
            "tool_log": state["tool_log"] + [entry]}


def tools_node(state: AgentState) -> dict:
    """Run every tool the LLM asked for. Errors become JSON, never crashes."""
    last = state["messages"][-1]
    tool_messages, outputs = [], []

    for call in last.tool_calls:
        tool = TOOLS_BY_NAME.get(call["name"])
        if tool is None:
            result = json.dumps({"status": "error",
                                 "message": f"Unknown tool '{call['name']}'"})
        else:
            try:
                result = tool.invoke(call["args"])
            except Exception as e:   # e.g. the LLM sent text where a number was expected
                result = json.dumps({"status": "error",
                                     "message": f"Invalid tool input: {e}"})
        tool_messages.append(
            ToolMessage(content=result, tool_call_id=call["id"], name=call["name"]))
        try:
            outputs.append(json.loads(result))
        except (TypeError, ValueError):
            outputs.append({"raw": str(result)[:500]})

    # attach the outputs to this iteration's log entry
    log = state["tool_log"][:-1] + [{**state["tool_log"][-1], "tool_outputs": outputs}]
    return {"messages": tool_messages, "tool_log": log}


def finalize_node(state: AgentState) -> dict:
    """Iteration limit reached: answer with what we have, call no more tools."""
    last = state["messages"][-1]
    # every tool call needs a matching result, so mark the unanswered ones as skipped
    skipped = [
        ToolMessage(content=json.dumps({"status": "skipped",
                                        "message": "Iteration limit reached"}),
                    tool_call_id=c["id"], name=c["name"])
        for c in last.tool_calls
    ]
    response = get_llm_with_tools().invoke(
        [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"] + skipped
        + [HumanMessage(content=FINALIZE_PROMPT)])
    answer = AIMessage(content=with_disclaimer(
        text_of(response) or "I reached the 5-iteration limit before I could finish."))

    entry = {"iteration": state["iterations"], "action": "final_answer_limit_reached",
             "skipped_tool_calls": [c["name"] for c in last.tool_calls]}
    return {"messages": skipped + [answer], "tool_log": state["tool_log"] + [entry]}


# ------------------------------------------------------------------ conditional edge
def route_after_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    if not last.tool_calls:
        return END                    # final answer, or a question to the user
    if state["iterations"] >= MAX_ITERATIONS:
        return "finalize"             # limit reached
    return "tools"


# ------------------------------------------------------------------ build the graph
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)
builder.add_node("finalize", finalize_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent,
                              {"tools": "tools", "finalize": "finalize", END: END})
builder.add_edge("tools", "agent")
builder.add_edge("finalize", END)
graph = builder.compile()


def run_turn(history: list, user_text: str) -> dict:
    """Run one user message. history = messages from earlier turns (for follow-ups)."""
    state = {"messages": history + [HumanMessage(content=user_text)],
             "iterations": 0, "tool_log": []}
    return graph.invoke(state)


if __name__ == "__main__":
    print("Graph structure (paste into mermaid.live for a picture):\n")
    print(graph.get_graph().draw_mermaid())

    question = "What are the symptoms of type 2 diabetes?"
    print(f"\nQuestion: {question}\n")
    result = run_turn([], question)
    for entry in result["tool_log"]:
        print(json.dumps(entry, indent=2, ensure_ascii=False)[:800])
    print("\nAnswer:\n", text_of(result["messages"][-1]))