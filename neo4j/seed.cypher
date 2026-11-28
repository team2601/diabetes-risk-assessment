// Diabetes knowledge graph (v2), built only from the 20 files in docs/.
// Every relationship has a `source` property = the docs/ file name without .txt,
// the same value ChromaDB stores as `topic`. scripts/seed_graph.py creates the
// Source nodes (title + URL) from docs/ and links every fact to them.
// Rule: never put a semicolon inside a text value, seed_graph.py splits on it.

// ---------------------------------------------------------------- reset
MATCH (n) DETACH DELETE n;

CREATE CONSTRAINT condition_name IF NOT EXISTS FOR (n:Condition) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT risk_factor_name IF NOT EXISTS FOR (n:RiskFactor) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT symptom_name IF NOT EXISTS FOR (n:Symptom) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT test_name IF NOT EXISTS FOR (n:ScreeningTest) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT complication_name IF NOT EXISTS FOR (n:Complication) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT prevention_name IF NOT EXISTS FOR (n:Prevention) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT treatment_name IF NOT EXISTS FOR (n:Treatment) REQUIRE n.name IS UNIQUE;
CREATE CONSTRAINT source_id IF NOT EXISTS FOR (n:Source) REQUIRE n.id IS UNIQUE;

// ---------------------------------------------------------------- conditions
UNWIND [
  {name: "Prediabetes", source: "prediabetes", preventable: true,
   aliases: ["pre-diabetes", "borderline diabetes"],
   description: "Blood sugar higher than normal but not high enough for type 2 diabetes. Often reversible with lifestyle changes.",
   symptoms_note: "Usually no clear symptoms, so it often goes undetected without a blood test."},
  {name: "Type 1 Diabetes", source: "diabetes_basics", preventable: false,
   aliases: ["type 1", "t1d", "type i diabetes"],
   description: "Autoimmune condition in which the body stops producing insulin. Most common in children and young adults but can occur at any age. Cannot currently be prevented.",
   symptoms_note: "Symptoms can appear suddenly over weeks or months and can be severe."},
  {name: "Type 2 Diabetes", source: "diabetes_basics", preventable: true,
   aliases: ["type 2", "t2d", "type ii diabetes", "diabetes", "diabetes mellitus"],
   description: "The body does not use insulin properly and gradually cannot produce enough. More than 95 percent of people with diabetes have type 2. Linked to genetics, ageing and lifestyle.",
   symptoms_note: "Symptoms can be mild or absent and may take several years to be noticed."},
  {name: "Gestational Diabetes", source: "gestational_diabetes", preventable: null,
   aliases: ["gestational", "diabetes in pregnancy", "pregnancy diabetes"],
   description: "Diabetes that develops during pregnancy in women who did not already have diabetes. Affects 5 to 9 percent of US pregnancies.",
   symptoms_note: "Usually no symptoms, so pregnant women are tested between 24 and 28 weeks of pregnancy."},
  {name: "Insulin Resistance", source: "insulin_resistance", preventable: null,
   aliases: ["insulin resistant"],
   description: "Cells in muscles, fat and liver do not respond well to insulin. Over time it can raise blood sugar into the prediabetes range. Can be reversed with activity and modest weight loss.",
   symptoms_note: "Usually no obvious symptoms."}
] AS row
MERGE (c:Condition {name: row.name})
SET c.source = row.source, c.preventable = row.preventable, c.aliases = row.aliases,
    c.description = row.description, c.symptoms_note = row.symptoms_note;

UNWIND [
  ["Insulin Resistance", "Prediabetes", "Without intervention, rising blood sugar first reaches the prediabetes range.", "insulin_resistance"],
  ["Prediabetes", "Type 2 Diabetes", "Lifestyle change programs can cut this risk by up to 58 percent.", "prediabetes"],
  ["Gestational Diabetes", "Type 2 Diabetes", "About 50 percent of women with gestational diabetes later develop type 2 diabetes.", "gestational_diabetes"]
] AS row
MATCH (a:Condition {name: row[0]}), (b:Condition {name: row[1]})
MERGE (a)-[r:CAN_PROGRESS_TO]->(b)
SET r.notes = row[2], r.source = row[3];

// ---------------------------------------------------------------- risk factors
// model_feature = the matching column in the ML dataset (null if none)
UNWIND [
  {name: "Overweight or obesity", modifiable: true, model_feature: "bmi",
   details: "BMI 25.0 to 29.9 is overweight, 30.0 or higher is obesity. For people of Asian descent risk can begin around BMI 23.0. Waist over 35 inches (women) or 40 inches (men) also raises risk."},
  {name: "Physical inactivity", modifiable: true, model_feature: null,
   details: "Being physically active fewer than 3 times a week."},
  {name: "Unhealthy diet", modifiable: true, model_feature: null,
   details: "Diet high in added sugars, refined carbohydrates and unhealthy fats."},
  {name: "High blood pressure", modifiable: true, model_feature: "hypertension",
   details: "Also called hypertension. Target for most adults with diabetes is below 130/80 mm Hg."},
  {name: "Smoking or tobacco use", modifiable: true, model_feature: "smoking_history",
   details: "Avoiding tobacco use helps prevent type 2 diabetes and its complications."},
  {name: "Age 45 or older", modifiable: false, model_feature: "age", details: null},
  {name: "Older than 25 during pregnancy", modifiable: false, model_feature: null, details: null},
  {name: "Family history of type 2 diabetes", modifiable: false, model_feature: null,
   details: "A parent, brother or sister with type 2 diabetes."},
  {name: "Family history of type 1 diabetes", modifiable: false, model_feature: null,
   details: "A parent, brother or sister with type 1 diabetes."},
  {name: "History of gestational diabetes", modifiable: false, model_feature: null, details: null},
  {name: "Gave birth to a baby over 9 pounds", modifiable: false, model_feature: null, details: null},
  {name: "Non-alcoholic fatty liver disease (NAFLD)", modifiable: false, model_feature: null, details: null},
  {name: "Polycystic ovary syndrome (PCOS)", modifiable: false, model_feature: null,
   details: "A hormone disorder."},
  {name: "Certain racial and ethnic backgrounds", modifiable: false, model_feature: null,
   details: "Including African American, Hispanic or Latino, American Indian, Alaska Native, and some Pacific Islander and Asian American populations."}
] AS row
MERGE (r:RiskFactor {name: row.name})
SET r.modifiable = row.modifiable, r.model_feature = row.model_feature, r.details = row.details;

// [risk factor, conditions it raises the risk of, source file]
UNWIND [
  ["Overweight or obesity", ["Prediabetes", "Type 2 Diabetes", "Gestational Diabetes"], "risk_factors"],
  ["Physical inactivity", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["Unhealthy diet", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["High blood pressure", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["Smoking or tobacco use", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["Age 45 or older", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["Family history of type 2 diabetes", ["Prediabetes", "Type 2 Diabetes", "Gestational Diabetes"], "risk_factors"],
  ["Family history of type 1 diabetes", ["Type 1 Diabetes"], "risk_factors"],
  ["History of gestational diabetes", ["Prediabetes", "Type 2 Diabetes", "Gestational Diabetes"], "risk_factors"],
  ["Gave birth to a baby over 9 pounds", ["Prediabetes", "Type 2 Diabetes", "Gestational Diabetes"], "risk_factors"],
  ["Non-alcoholic fatty liver disease (NAFLD)", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["Certain racial and ethnic backgrounds", ["Prediabetes", "Type 2 Diabetes"], "risk_factors"],
  ["Older than 25 during pregnancy", ["Gestational Diabetes"], "risk_factors"],
  ["Polycystic ovary syndrome (PCOS)", ["Gestational Diabetes"], "risk_factors"],
  ["Overweight or obesity", ["Insulin Resistance"], "insulin_resistance"],
  ["Physical inactivity", ["Insulin Resistance"], "insulin_resistance"],
  ["Family history of type 2 diabetes", ["Insulin Resistance"], "insulin_resistance"],
  ["High blood pressure", ["Insulin Resistance"], "insulin_resistance"],
  ["Polycystic ovary syndrome (PCOS)", ["Insulin Resistance"], "insulin_resistance"]
] AS row
MATCH (r:RiskFactor {name: row[0]})
UNWIND row[1] AS condition_name
MATCH (c:Condition {name: condition_name})
MERGE (r)-[rel:INCREASES_RISK_OF]->(c)
SET rel.source = row[2];

// ---------------------------------------------------------------- symptoms
// [symptom, conditions, source file]
UNWIND [
  ["Frequent urination", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Increased thirst", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Increased hunger", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Unexplained weight loss", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Fatigue", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Irritability or mood changes", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Blurred vision", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Frequent urinary tract or yeast infections", ["Type 1 Diabetes", "Type 2 Diabetes"], "symptoms"],
  ["Nausea", ["Type 1 Diabetes"], "symptoms"],
  ["Vomiting", ["Type 1 Diabetes"], "symptoms"],
  ["Stomach pain", ["Type 1 Diabetes"], "symptoms"],
  ["Slow-healing cuts or sores", ["Type 2 Diabetes"], "symptoms"],
  ["Numbness or tingling in hands or feet", ["Type 2 Diabetes"], "symptoms"],
  ["Dark patches of skin (acanthosis nigricans)", ["Type 2 Diabetes"], "symptoms"],
  ["Dark patches of skin (acanthosis nigricans)", ["Insulin Resistance", "Prediabetes"], "insulin_resistance"]
] AS row
MERGE (s:Symptom {name: row[0]})
WITH s, row
UNWIND row[1] AS condition_name
MATCH (c:Condition {name: condition_name})
MERGE (c)-[rel:HAS_SYMPTOM]->(s)
SET rel.source = row[2];

// ---------------------------------------------------------------- tests
// model_feature links the test to the ML dataset column it matches
UNWIND [
  {name: "HbA1c test", model_feature: "HbA1c_level",
   normal: "Below 5.7%", prediabetes_range: "5.7% to 6.4%", diabetes_threshold: "6.5% or higher",
   notes: "Average blood sugar over the past 2 to 3 months. No fasting needed. Anemia, kidney failure, liver disease or pregnancy can affect accuracy. Most adults with diabetes aim for 7% or lower."},
  {name: "Fasting plasma glucose", model_feature: null,
   normal: "99 mg/dL or below", prediabetes_range: "100 to 125 mg/dL", diabetes_threshold: "126 mg/dL or higher",
   notes: "Measured after an overnight fast of at least 8 hours."},
  {name: "Oral glucose tolerance test", model_feature: null,
   normal: "Below 140 mg/dL", prediabetes_range: "140 to 199 mg/dL", diabetes_threshold: "200 mg/dL or higher",
   notes: "Blood sugar measured before and 2 hours after drinking a glucose liquid."},
  {name: "Random plasma glucose test", model_feature: "blood_glucose_level",
   normal: null, prediabetes_range: null, diabetes_threshold: "200 mg/dL or higher, especially with classic symptoms",
   notes: "Measured at any time of day without fasting."},
  {name: "Autoantibody blood test", model_feature: null,
   normal: null, prediabetes_range: null, diabetes_threshold: null,
   notes: "Checks for immune markers linked to type 1 diabetes."},
  {name: "Ketone test", model_feature: null,
   normal: null, prediabetes_range: null, diabetes_threshold: null,
   notes: "Urine or blood test for diabetic ketoacidosis. Blood ketones of 1.6 mmol/L or higher need emergency care."},
  {name: "Glucose screening test (1-hour)", model_feature: null,
   normal: "Below 140 mg/dL", prediabetes_range: null, diabetes_threshold: null,
   notes: "Drink a sugary liquid, blood drawn 1 hour later. 140 mg/dL or higher usually needs a follow-up oral glucose tolerance test."}
] AS row
MERGE (t:ScreeningTest {name: row.name})
SET t.model_feature = row.model_feature, t.normal = row.normal,
    t.prediabetes_range = row.prediabetes_range, t.diabetes_threshold = row.diabetes_threshold,
    t.notes = row.notes;

// [condition, tests, when used, source file]
UNWIND [
  ["Prediabetes", ["HbA1c test", "Fasting plasma glucose", "Oral glucose tolerance test"], null, "testing"],
  ["Type 2 Diabetes", ["HbA1c test", "Fasting plasma glucose", "Oral glucose tolerance test", "Random plasma glucose test"], null, "testing"],
  ["Type 1 Diabetes", ["HbA1c test", "Fasting plasma glucose", "Random plasma glucose test"], null, "testing"],
  ["Type 1 Diabetes", ["Autoantibody blood test", "Ketone test"], "Extra tests when a doctor suspects type 1 diabetes", "testing"],
  ["Gestational Diabetes", ["Glucose screening test (1-hour)", "Oral glucose tolerance test"], "Between 24 and 28 weeks of pregnancy, or earlier with strong risk factors", "testing"]
] AS row
MATCH (c:Condition {name: row[0]})
UNWIND row[1] AS test_name
MATCH (t:ScreeningTest {name: test_name})
MERGE (c)-[rel:DIAGNOSED_BY]->(t)
SET rel.when_used = row[2], rel.source = row[3];

// ---------------------------------------------------------------- complications
UNWIND [
  {name: "Heart disease", kind: "long-term", model_feature: "heart_disease",
   details: "Higher risk of cardiovascular disease and heart attack. Controlling blood pressure, cholesterol and blood sugar and not smoking lowers the risk."},
  {name: "Stroke", kind: "long-term", model_feature: null, details: null},
  {name: "Kidney disease", kind: "long-term", model_feature: null,
   details: "Can lead to kidney failure. Yearly urine albumin and eGFR tests find early changes."},
  {name: "Eye damage (retinopathy)", kind: "long-term", model_feature: null,
   details: "Also cataracts and glaucoma. A leading cause of preventable blindness. Regular dilated eye exams."},
  {name: "Nerve damage (neuropathy)", kind: "long-term", model_feature: null,
   details: "Numbness, tingling, burning pain or loss of feeling, most often in the legs and feet."},
  {name: "Foot problems", kind: "long-term", model_feature: null,
   details: "Unnoticed injuries, slow-healing ulcers, infections and amputations. Daily foot checks."},
  {name: "Gum, skin and hearing problems", kind: "long-term", model_feature: null, details: null},
  {name: "Hypoglycemia (low blood sugar)", kind: "acute", model_feature: null,
   details: "Blood sugar below 70 mg/dL, severe below 54 mg/dL. Most common with insulin or some diabetes pills. Treat with the 15-15 rule."},
  {name: "Diabetic ketoacidosis (DKA)", kind: "acute", model_feature: null,
   details: "Life-threatening buildup of ketones from a severe lack of insulin. Most common in type 1 diabetes but can happen in type 2."}
] AS row
MERGE (x:Complication {name: row.name})
SET x.kind = row.kind, x.model_feature = row.model_feature, x.details = row.details;

// [condition, complications, source file]
UNWIND [
  ["Type 1 Diabetes", ["Heart disease", "Stroke", "Kidney disease", "Eye damage (retinopathy)", "Nerve damage (neuropathy)", "Foot problems", "Gum, skin and hearing problems", "Hypoglycemia (low blood sugar)", "Diabetic ketoacidosis (DKA)"], "complications"],
  ["Type 2 Diabetes", ["Heart disease", "Stroke", "Kidney disease", "Eye damage (retinopathy)", "Nerve damage (neuropathy)", "Foot problems", "Gum, skin and hearing problems", "Hypoglycemia (low blood sugar)", "Diabetic ketoacidosis (DKA)"], "complications"],
  ["Prediabetes", ["Heart disease", "Stroke"], "prediabetes"]
] AS row
MATCH (c:Condition {name: row[0]})
UNWIND row[1] AS complication_name
MATCH (x:Complication {name: complication_name})
MERGE (c)-[rel:CAN_LEAD_TO]->(x)
SET rel.source = row[2];

// ---------------------------------------------------------------- prevention
// [prevention step, details, risk factors it reduces, source file]
UNWIND [
  ["Lose 5 to 7 percent of body weight", "About 10 to 14 pounds for a 200-pound person. Gradual changes, not fad diets.", ["Overweight or obesity"], "prevention"],
  ["150 minutes of activity per week", "For example 30 minutes of brisk walking 5 days a week. Add muscle-strengthening on 2 days.", ["Physical inactivity", "Overweight or obesity"], "physical_activity"],
  ["Reduce long periods of sitting", "Start with 10 minutes at a time if you have not been active.", ["Physical inactivity"], "prevention"],
  ["Healthy eating plan", "Smaller portions, less saturated fat, trans fat and added sugar, more vegetables, whole grains and lean protein, water instead of sugary drinks.", ["Unhealthy diet", "Overweight or obesity"], "prevention"],
  ["Blood pressure control", "Through nutrition, exercise and medical follow-up.", ["High blood pressure"], "prevention"],
  ["Avoid smoking or tobacco", null, ["Smoking or tobacco use"], "prevention"],
  ["Lifestyle change program (National DPP)", "Can cut type 2 diabetes risk by up to 58 percent, and 71 percent for people over 60.", ["Overweight or obesity", "Physical inactivity", "Unhealthy diet"], "prediabetes"]
] AS row
MERGE (p:Prevention {name: row[0]})
SET p.details = row[1]
WITH p, row
UNWIND row[2] AS risk_name
MATCH (r:RiskFactor {name: risk_name})
MERGE (p)-[rel:REDUCES]->(r)
SET rel.source = row[3];

// ---------------------------------------------------------------- treatments
UNWIND [
  ["Insulin", "Type 1 needs it every day. Some people with type 2 or gestational diabetes also need it. Can cause low blood sugar."],
  ["Metformin", "Often the first medicine for type 2. Lowers glucose released by the liver."],
  ["Other type 2 medicines", "GLP-1 receptor agonists, SGLT2 inhibitors, DPP-4 inhibitors, sulfonylureas and thiazolidinediones. Some protect the heart and kidneys."],
  ["Healthy eating and physical activity", "The base of treatment for every type of diabetes."]
] AS row
MERGE (t:Treatment {name: row[0]})
SET t.details = row[1];

// [condition, treatments, notes, source file]
UNWIND [
  ["Type 1 Diabetes", ["Insulin", "Healthy eating and physical activity"], null, "medications_treatments"],
  ["Type 2 Diabetes", ["Metformin", "Other type 2 medicines", "Insulin", "Healthy eating and physical activity"], null, "medications_treatments"],
  ["Gestational Diabetes", ["Healthy eating and physical activity", "Insulin"], "Insulin or another pregnancy-safe medicine only if eating and activity are not enough. Do not try to lose weight during pregnancy.", "gestational_diabetes"]
] AS row
MATCH (c:Condition {name: row[0]})
UNWIND row[1] AS treatment_name
MATCH (t:Treatment {name: treatment_name})
MERGE (c)-[rel:TREATED_WITH]->(t)
SET rel.notes = row[2], rel.source = row[3];

// Low blood sugar risk of some treatments
MATCH (t:Treatment) WHERE t.name IN ["Insulin", "Other type 2 medicines"]
MATCH (h:Complication {name: "Hypoglycemia (low blood sugar)"})
MERGE (t)-[rel:CAN_CAUSE]->(h)
SET rel.source = "hypoglycemia";
