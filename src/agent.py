"""
The diabetes agent: a LangGraph ReAct loop.

    START -> agent -> (if a tool is needed) -> tools -> agent -> ... -> END
                   -> (if final answer)     -> END

- "agent" node: the LLM, with the 3 tools attached, decides to call a tool or answer.
- "tools" node: runs the requested tool(s) and returns the results to the LLM.
- After MAX_ITERATIONS model calls, the LLM is called WITHOUT tools to force a final answer.
- A MemorySaver keeps the conversation per thread_id, so the user can give
  age, bmi, etc. over several messages.

Run an interactive test from the repo root:   python -m src.agent
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.config import MAX_ITERATIONS, get_llm
from src.prompts import FINAL_ANSWER_NUDGE, SYSTEM_PROMPT
from src.tools import TOOLS


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iterations: int  # model calls made for the current user message


def build_agent():
    llm = get_llm()
    llm_with_tools = llm.bind_tools(TOOLS)

    def call_model(state: AgentState):
        n = state.get("iterations", 0)
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        if n >= MAX_ITERATIONS:
            # limit reached: no tools, the model must answer now
            response = llm.invoke(messages + [HumanMessage(content=FINAL_ANSWER_NUDGE)])
        else:
            response = llm_with_tools.invoke(messages)
        return {"messages": [response], "iterations": n + 1}

    def route(state: AgentState):
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=MemorySaver())


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def _text(content) -> str:
    """Some models (Gemini) return a list of content blocks instead of a string."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def _tools_used(messages) -> list:
    """Names of the tools called while answering the latest user message."""
    used = []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, AIMessage):
            used = [c["name"] for c in (msg.tool_calls or [])] + used
    return used


def chat_with_trace(message: str, thread_id: str = "default") -> dict:
    """Send one user message. Returns {"answer": str, "tools_used": [names]}."""
    try:
        result = get_agent().invoke(
            {"messages": [HumanMessage(content=message)], "iterations": 0},
            config={"configurable": {"thread_id": thread_id}, "recursion_limit": 25},
        )
        answer = _text(result["messages"][-1].content).strip()
        return {
            "answer": answer or "Sorry, I could not produce an answer. Please try again.",
            "tools_used": _tools_used(result["messages"]),
        }
    except Exception as e:
        return {"answer": f"Sorry, something went wrong: {e}", "tools_used": []}


def chat(message: str, thread_id: str = "default") -> str:
    return chat_with_trace(message, thread_id)["answer"]


if __name__ == "__main__":
    print("Diabetes agent. Type 'quit' to exit.\n")
    while True:
        user = input("You: ").strip()
        if user.lower() in {"quit", "exit", "q"}:
            break
        if not user:
            continue
        out = chat_with_trace(user, thread_id="cli")
        print(f"\n[tools used: {out['tools_used'] or 'none'}]")
        print(f"Agent: {out['answer']}\n")