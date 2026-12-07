# Test scenario results

Each scenario's full log is in `logs/`. Running only some scenarios updates just their rows.

| # | Scenario | Purpose | Iterations | Tools called | Result | Last run | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | symptoms_fact_question | A simple fact question: the agent uses one fitting tool and stops early. | 2 | query_knowledge_graph | PASS | 2026-12-05 18:39 | `test_01_symptoms_fact_question.jsonl` |
| 2 | prevention_advice | An advice question: the agent searches the health documents and cites sources. | 2 | query_knowledge_graph, search_health_docs | PASS | 2026-12-07 15:42 | `test_02_prevention_advice.jsonl` |
| 3 | full_risk_assessment | A risk question with all required values: the agent combines several tools. | 2 | predict_diabetes_risk, query_knowledge_graph, search_health_docs | PASS | 2026-12-07 15:42 | `test_03_full_risk_assessment.jsonl` |
| 4 | missing_information | Required values are missing: the agent asks for them, then continues. | 1 + 4 | predict_diabetes_risk, query_knowledge_graph, query_knowledge_graph, search_health_docs | PASS | 2026-12-05 18:39 | `test_04_missing_information.jsonl` |
| 5 | invalid_input | An impossible value: the agent does not crash and asks the user to correct it. | 2 | predict_diabetes_risk | PASS | 2026-12-05 18:39 | `test_05_invalid_input.jsonl` |
| 6 | graph_tool_failure | A tool fails (Neo4j unreachable): the agent continues with the other tools. | 2 | predict_diabetes_risk, query_knowledge_graph, query_knowledge_graph, search_health_docs | PASS | 2026-12-06 21:10 | `test_06_graph_tool_failure.jsonl` |
| 7 | iteration_limit | More steps than allowed: the agent stops at 5 iterations and lists what is unresolved. | 5 | predict_diabetes_risk, query_knowledge_graph, query_knowledge_graph, query_knowledge_graph, search_health_docs | PASS | 2026-12-05 18:39 | `test_07_iteration_limit.jsonl` |
| 8 | out_of_scope | An unrelated question: the agent declines politely without calling tools. | 1 | none | PASS | 2026-12-05 18:39 | `test_08_out_of_scope.jsonl` |

Test 6 simulates a Neo4j failure inside the graph tool (same error message as a paused Aura instance).
CHECK means an automatic check did not pass: read that log and decide whether the behaviour is still acceptable or the prompt needs a change.
