# Test scenario results

Run on 2026-12-06 21:10. Each scenario's full log is in `logs/`.

| # | Scenario | Purpose | Iterations | Tools called | Result | Log |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | graph_tool_failure | A tool fails (Neo4j unreachable): the agent continues with the other tools. | 2 | predict_diabetes_risk, query_knowledge_graph, query_knowledge_graph, search_health_docs | PASS | `test_06_graph_tool_failure.jsonl` |

Test 6 simulates a Neo4j failure inside the graph tool (same error message as a paused Aura instance).
CHECK means an automatic check did not pass: read that log and decide whether the behaviour is still acceptable or the prompt needs a change.
