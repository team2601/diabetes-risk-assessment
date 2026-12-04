"""
The three tools the agent can call.

Each Python function below is wrapped with @tool. LangChain reads the
function name, its typed arguments and its docstring, and turns them into a
tool description (name + explanation + JSON schema) that is sent to the LLM.
The LLM never sees our code, only these descriptions, so the docstrings are
the LLM's instructions for when and how to use each tool.

Every tool returns a JSON string, the structured format the course asks for.

Run a quick test from the repo root:   python -m src.tools
"""

import json
from typing import Optional

from langchain_core.tools import tool

from src import graph_tool, ml_tool, vector_tool


@tool
def predict_diabetes_risk(age: float, bmi: float, hba1c: float, blood_glucose: float,
                          gender: Optional[str] = None,
                          hypertension: Optional[str] = None,
                          heart_disease: Optional[str] = None,
                          smoking_history: Optional[str] = None) -> str:
    """Estimate a person's diabetes risk (low / moderate / high) with a trained
    XGBoost model. Returns risk_probability, risk_category and imputed_features.

    Required: age in years, bmi in kg/m2, hba1c in percent (e.g. 5.7),
    blood_glucose in mg/dL (a reading taken at any time of day).
    Optional: gender (Female, Male or Other), hypertension (yes or no),
    heart_disease (yes or no), smoking_history (never, former, current,
    not current, ever, or No Info).

    Only call this when age, bmi, hba1c and blood_glucose are all known.
    If any of them is missing, ask the user for it instead of guessing.
    Optional values that are missing are filled in and listed in imputed_features;
    mention them in the answer."""
    features = {k: v for k, v in {
        "age": age, "bmi": bmi, "hba1c": hba1c, "blood_glucose": blood_glucose,
        "gender": gender, "hypertension": hypertension,
        "heart_disease": heart_disease, "smoking_history": smoking_history,
    }.items() if v is not None}
    return json.dumps(ml_tool.predict_diabetes_risk(features))


@tool
def search_health_docs(query: str, k: int = 3) -> str:
    """Search 20 trusted health-education documents (CDC, NIH/NIDDK, WHO,
    American Diabetes Association) about diabetes, prediabetes, gestational
    diabetes, symptoms, testing, A1C, prevention, healthy eating, physical
    activity, weight, medicines, low and high blood sugar, complications and
    mental health.

    Use it for explanations, advice and "how / why" questions.
    Write the query in plain English, e.g. "how to lower A1C".
    k = number of passages to return (1 to 5, default 3).
    Each result has a title and source_url: cite the source_url of every
    passage you use."""
    return json.dumps(vector_tool.search_health_docs(query, k))


@tool
def query_knowledge_graph(entity: str, query_type: str) -> str:
    """Look up structured facts in the diabetes knowledge graph (Neo4j).
    Every result row includes a source_url to cite.

    query_type and what entity must be:
    - overview, risk_factors, symptoms, screening_tests, complications,
      prevention, treatments, progression: entity = a condition name:
      "Prediabetes", "Type 1 Diabetes", "Type 2 Diabetes",
      "Gestational Diabetes" or "Insulin Resistance"
      (short forms such as "type 2" or "diabetes" also work).
    - model_feature: entity = one of the ML model's inputs (age, bmi, hba1c,
      blood_glucose, hypertension, heart_disease, smoking_history).
      Returns what the graph knows about that input: normal / prediabetes /
      diabetes ranges, linked conditions and prevention steps. Use it to
      explain a user's values after a prediction.
    - related: entity = any node name, e.g. "HbA1c test" or
      "Overweight or obesity". Returns all directly connected nodes.

    Status values: ok, no_results (entity exists but has nothing of that type),
    not_found (unknown entity, the reply lists the known conditions), error."""
    return json.dumps(graph_tool.query_knowledge_graph(entity, query_type))


TOOLS = [predict_diabetes_risk, search_health_docs, query_knowledge_graph]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


if __name__ == "__main__":
    print("Tool schemas the LLM will see:\n")
    for t in TOOLS:
        print(f"- {t.name}: {list(t.args)}")

    print("\n--- predict_diabetes_risk")
    print(predict_diabetes_risk.invoke(
        {"age": 50, "bmi": 33, "hba1c": 7.0, "blood_glucose": 160}))

    print("\n--- search_health_docs")
    print(search_health_docs.invoke({"query": "how to prevent prediabetes"})[:400], "...")

    print("\n--- query_knowledge_graph")
    print(query_knowledge_graph.invoke(
        {"entity": "hba1c", "query_type": "model_feature"})[:400], "...")