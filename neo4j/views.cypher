// =====================================================================
// Clear views of the diabetes knowledge graph
// Paste ONE query at a time into the Aura Query editor and run it.
// Each view shows one part of the graph instead of everything at once.
// Source nodes (from scripts/seed_graph.py) are hidden in every view
// except view 10.
// =====================================================================


// ---------------------------------------------------------------------
// 0. The schema: one circle per label, one arrow per relationship type.
//    Best single picture of "what is in the graph" (for slides too).
// ---------------------------------------------------------------------
CALL db.schema.visualization()


// ---------------------------------------------------------------------
// 1. The 5 conditions and how they lead to each other
// ---------------------------------------------------------------------
MATCH (c:Condition)
OPTIONAL MATCH p = (c)-[:CAN_PROGRESS_TO]->(:Condition)
RETURN c, p


// ---------------------------------------------------------------------
// 2. Everything about ONE condition (change the name to explore another:
//    "Prediabetes", "Type 1 Diabetes", "Gestational Diabetes", "Insulin Resistance")
// ---------------------------------------------------------------------
MATCH (c:Condition {name: "Type 2 Diabetes"})-[r]-(n)
WHERE NOT n:Source
RETURN c, r, n


// ---------------------------------------------------------------------
// 3. Risk factors -> conditions
// ---------------------------------------------------------------------
MATCH p = (:RiskFactor)-[:INCREASES_RISK_OF]->(:Condition)
RETURN p


// ---------------------------------------------------------------------
// 4. Prevention chain for one condition:
//    prevention step -> risk factor it reduces -> condition
// ---------------------------------------------------------------------
MATCH p = (:Prevention)-[:REDUCES]->(:RiskFactor)-[:INCREASES_RISK_OF]->(:Condition {name: "Type 2 Diabetes"})
RETURN p


// ---------------------------------------------------------------------
// 5. Symptoms (shared ones sit between type 1 and type 2)
// ---------------------------------------------------------------------
MATCH p = (:Condition)-[:HAS_SYMPTOM]->(:Symptom)
RETURN p


// ---------------------------------------------------------------------
// 6. Tests used to diagnose each condition
// ---------------------------------------------------------------------
MATCH p = (:Condition)-[:DIAGNOSED_BY]->(:ScreeningTest)
RETURN p


// ---------------------------------------------------------------------
// 7. Complications and treatments
// ---------------------------------------------------------------------
MATCH p = (:Condition)-[:CAN_LEAD_TO|TREATED_WITH]->()
RETURN p


// ---------------------------------------------------------------------
// 8. How the ML model's inputs connect to the graph
//    (nodes that carry a model_feature + the conditions they touch)
// ---------------------------------------------------------------------
MATCH (n) WHERE n.model_feature IS NOT NULL
OPTIONAL MATCH p = (n)-[:INCREASES_RISK_OF|DIAGNOSED_BY|CAN_LEAD_TO]-(:Condition)
RETURN n, p


// ---------------------------------------------------------------------
// 9. The whole graph WITHOUT the Source nodes
//    (still busy, use for an overview only)
// ---------------------------------------------------------------------
MATCH (a)-[r]->(b)
WHERE NOT a:Source AND NOT b:Source
RETURN a, r, b


// ---------------------------------------------------------------------
// 10. Which document backs which facts, for one condition
//     (only after running scripts/seed_graph.py)
// ---------------------------------------------------------------------
MATCH (c:Condition {name: "Type 2 Diabetes"})-[r]-(n)-[d:DESCRIBED_IN]->(s:Source)
WHERE NOT n:Source
RETURN c, r, n, d, s
LIMIT 60


// =====================================================================
// TABLE views (switch the result to Table): easiest to read and check
// =====================================================================

// T1. Test thresholds
MATCH (t:ScreeningTest)
RETURN t.name AS test, t.normal AS normal, t.prediabetes_range AS prediabetes,
       t.diabetes_threshold AS diabetes, t.model_feature AS model_feature
ORDER BY test


// T2. Risk factors per condition
MATCH (r:RiskFactor)-[:INCREASES_RISK_OF]->(c:Condition)
RETURN c.name AS condition, collect(r.name) AS risk_factors
ORDER BY condition


// T3. Node and relationship counts
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS nodes ORDER BY label
