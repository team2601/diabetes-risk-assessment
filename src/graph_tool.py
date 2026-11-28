"""
Neo4j knowledge-graph tool.

query_knowledge_graph(entity, query_type) -> dict (JSON-ready)

query_type            entity                                   returns
-------------------   --------------------------------------   ---------------------------------------
overview              a condition                              description, symptoms note, preventable
risk_factors          a condition                              risk factors (+ modifiable, model feature)
symptoms              a condition                              symptoms
screening_tests       a condition                              tests with normal / prediabetes / diabetes ranges
complications         a condition                              long-term and acute complications
prevention            a condition                              prevention steps + the risk factors they reduce
treatments            a condition                              treatments
progression           a condition                              what it can progress to / develop from
model_feature         an ML dataset column (bmi, HbA1c_level,  what the graph knows about that input:
                      blood_glucose_level, hypertension,        thresholds, linked conditions, prevention
                      heart_disease, smoking_history, age)
related               any node name                            all direct neighbours

Conditions: Prediabetes, Type 1 Diabetes, Type 2 Diabetes, Gestational Diabetes,
Insulin Resistance (aliases like "type 2", "t2d" or "diabetes" also work).
Every fact row carries source_url = the same document ChromaDB retrieves from.
"""

import os

from neo4j import GraphDatabase

import src.config  # noqa: F401  (loads .env)

SOURCE = "OPTIONAL MATCH (src:Source {id: rel.source})"

CONDITION_QUERIES = {
    "overview": """
        MATCH (c:Condition {name: $name})
        OPTIONAL MATCH (src:Source {id: c.source})
        RETURN c.description AS description, c.symptoms_note AS symptoms_note,
               c.preventable AS preventable, src.url AS source_url
    """,
    "risk_factors": f"""
        MATCH (r:RiskFactor)-[rel:INCREASES_RISK_OF]->(c:Condition {{name: $name}})
        {SOURCE}
        RETURN r.name AS risk_factor, r.modifiable AS modifiable,
               r.model_feature AS model_feature, r.details AS details, src.url AS source_url
        ORDER BY modifiable DESC, risk_factor
    """,
    "symptoms": f"""
        MATCH (c:Condition {{name: $name}})-[rel:HAS_SYMPTOM]->(s:Symptom)
        {SOURCE}
        RETURN s.name AS symptom, src.url AS source_url
        ORDER BY symptom
    """,
    "screening_tests": f"""
        MATCH (c:Condition {{name: $name}})-[rel:DIAGNOSED_BY]->(t:ScreeningTest)
        {SOURCE}
        RETURN t.name AS test, t.normal AS normal, t.prediabetes_range AS prediabetes_range,
               t.diabetes_threshold AS diabetes_threshold, t.notes AS notes,
               rel.when_used AS when_used, t.model_feature AS model_feature,
               src.url AS source_url
        ORDER BY test
    """,
    "complications": f"""
        MATCH (c:Condition {{name: $name}})-[rel:CAN_LEAD_TO]->(x:Complication)
        {SOURCE}
        RETURN x.name AS complication, x.kind AS kind, x.details AS details,
               src.url AS source_url
        ORDER BY kind DESC, complication
    """,
    "prevention": f"""
        MATCH (p:Prevention)-[rel:REDUCES]->(r:RiskFactor)-[:INCREASES_RISK_OF]->(c:Condition {{name: $name}})
        {SOURCE}
        RETURN p.name AS prevention, p.details AS details,
               collect(DISTINCT r.name) AS reduces_risk_factors,
               collect(DISTINCT src.url) AS source_urls
        ORDER BY prevention
    """,
    "treatments": f"""
        MATCH (c:Condition {{name: $name}})-[rel:TREATED_WITH]->(t:Treatment)
        {SOURCE}
        RETURN t.name AS treatment, t.details AS details, rel.notes AS notes,
               src.url AS source_url
        ORDER BY treatment
    """,
    "progression": f"""
        MATCH (c:Condition {{name: $name}})-[rel:CAN_PROGRESS_TO]-(other:Condition)
        {SOURCE}
        RETURN CASE WHEN startNode(rel) = c THEN 'can progress to' ELSE 'can develop from' END
                 AS direction,
               other.name AS condition, rel.notes AS notes, src.url AS source_url
    """,
}

RELATED_QUERY = """
    MATCH (n {name: $name})-[rel]-(m)
    WHERE NOT m:Source
    RETURN type(rel) AS relationship,
           CASE WHEN startNode(rel) = n THEN 'outgoing' ELSE 'incoming' END AS direction,
           labels(m)[0] AS node_type, m.name AS name
    ORDER BY relationship, name
    LIMIT 40
"""

MODEL_FEATURE_QUERY = """
    MATCH (n) WHERE n.model_feature = $feature
    OPTIONAL MATCH (n)-[rel]-(c:Condition)
    OPTIONAL MATCH (p:Prevention)-[:REDUCES]->(n)
    OPTIONAL MATCH (n)-[:DESCRIBED_IN]->(src:Source)
    RETURN labels(n)[0] AS node_type, n.name AS name, n.details AS details,
           n.normal AS normal, n.prediabetes_range AS prediabetes_range,
           n.diabetes_threshold AS diabetes_threshold, n.notes AS notes,
           collect(DISTINCT type(rel) + ' ' + c.name) AS linked_conditions,
           collect(DISTINCT p.name) AS prevention,
           collect(DISTINCT src.url) AS source_urls
"""

RESOLVE_QUERY = """
    MATCH (n)
    WHERE n.name IS NOT NULL AND NOT n:Source
      AND (toLower(n.name) = toLower($entity)
           OR toLower($entity) IN [a IN coalesce(n.aliases, []) | toLower(a)])
    RETURN n.name AS name, labels(n)[0] AS label
    LIMIT 1
"""

# ML input names (as the agent / dataset may spell them) -> dataset column
MODEL_FEATURES = {
    "age": "age",
    "bmi": "bmi",
    "hypertension": "hypertension",
    "blood_pressure": "hypertension",
    "heart_disease": "heart_disease",
    "smoking_history": "smoking_history",
    "smoking": "smoking_history",
    "hba1c_level": "HbA1c_level",
    "hba1c": "HbA1c_level",
    "a1c": "HbA1c_level",
    "blood_glucose_level": "blood_glucose_level",
    "blood_glucose": "blood_glucose_level",
    "glucose": "blood_glucose_level",
}

QUERY_TYPES = list(CONDITION_QUERIES) + ["model_feature", "related"]

_driver = None


def _get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI"),
            auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
        )
    return _driver


def _error(message: str) -> dict:
    return {"status": "error", "message": message}


def query_knowledge_graph(entity: str, query_type: str) -> dict:
    query_type = (query_type or "").strip().lower()
    if query_type not in QUERY_TYPES:
        return _error(f"query_type must be one of {QUERY_TYPES}")
    if entity is None or not str(entity).strip():
        return _error("entity is empty")
    entity = str(entity).strip()

    try:
        with _get_driver().session() as session:
            # --- ML feature lookups: entity is a dataset column, not a node name
            if query_type == "model_feature":
                feature = MODEL_FEATURES.get(entity.lower().replace(" ", "_"))
                if feature is None:
                    return {"status": "not_found", "entity": entity, "query_type": query_type,
                            "known_features": sorted(set(MODEL_FEATURES.values()))}
                rows = session.run(MODEL_FEATURE_QUERY, feature=feature).data()
                if not rows:
                    return {"status": "no_results", "entity": feature, "query_type": query_type,
                            "message": f"The graph has nothing linked to '{feature}'."}
                return {"status": "ok", "entity": feature, "query_type": query_type, "results": rows}

            # --- every other query: find the node by name or alias first
            hit = session.run(RESOLVE_QUERY, entity=entity).single()
            if hit is None:
                known = session.run(
                    "MATCH (c:Condition) RETURN c.name AS name ORDER BY name").value()
                return {"status": "not_found", "entity": entity, "query_type": query_type,
                        "known_conditions": known}
            name, label = hit["name"], hit["label"]

            if query_type in CONDITION_QUERIES and label != "Condition":
                return _error(f"'{name}' is a {label}, not a condition. "
                              f"Use query_type 'related' for it.")

            query = CONDITION_QUERIES.get(query_type, RELATED_QUERY)
            rows = session.run(query, name=name).data()
            if not rows:
                result = {"status": "no_results", "entity": name, "query_type": query_type,
                          "message": f"The graph has no {query_type} for {name}."}
                if label == "Condition":
                    result["overview"] = session.run(
                        CONDITION_QUERIES["overview"], name=name).data()
                return result
            return {"status": "ok", "entity": name, "query_type": query_type, "results": rows}
    except Exception as e:
        return _error(f"Graph query failed: {e}")


if __name__ == "__main__":
    import json

    def show(label, result):
        print(f"\n=== {label}")
        print(json.dumps(result, indent=2, ensure_ascii=False)[:1200])

    for qt in CONDITION_QUERIES:
        show(f"Type 2 Diabetes / {qt}", query_knowledge_graph("Type 2 Diabetes", qt))
    show("alias 't2d' / symptoms", query_knowledge_graph("t2d", "symptoms"))
    show("Gestational / symptoms (none -> no_results)", query_knowledge_graph("Gestational Diabetes", "symptoms"))
    show("model_feature hba1c", query_knowledge_graph("hba1c", "model_feature"))
    show("model_feature bmi", query_knowledge_graph("bmi", "model_feature"))
    show("related HbA1c test", query_knowledge_graph("HbA1c test", "related"))
    show("not a condition", query_knowledge_graph("HbA1c test", "symptoms"))
    show("unknown entity", query_knowledge_graph("Cancer", "symptoms"))
    show("bad query type", query_knowledge_graph("Type 2 Diabetes", "cure"))
    show("empty entity", query_knowledge_graph("   ", "symptoms"))
