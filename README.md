# Diabetes Risk Assessment Assistant

An agentic AI application built with **LangGraph**. A user asks about their diabetes risk, symptoms, tests, prevention or treatment; an LLM agent decides which of three tools to use (an XGBoost model, a ChromaDB search over health documents, and a Neo4j knowledge graph), runs them in a loop of at most 5 iterations, and answers using only the tool results, with sources.

Data Science, Fall 2026 · Agentic AI Project · team2601

> **Educational use only.** The assistant gives estimates, not medical diagnoses. Every answer ends with a reminder to consult a doctor.

---

## Contents

1. [Architecture](#architecture)
2. [How it works](#how-it-works)
3. [Repository structure](#repository-structure)
4. [Setup](#setup)
5. [Build the tools](#build-the-tools)
6. [Run the assistant](#run-the-assistant)
7. [The three tools](#the-three-tools)
8. [The agent loop](#the-agent-loop)
9. [Machine learning model](#machine-learning-model)
10. [Test results](#test-results)
11. [Troubleshooting](#troubleshooting)
12. [Limitations](#limitations)

---

## Architecture

![Architecture: LangGraph workflow and tool connections](diagrams/architecture.png)

The source of the diagram is [`diagrams/architecture.mmd`](diagrams/architecture.mmd) (Mermaid). The bare LangGraph graph can also be printed from the code with `python -m src.agent`.

## How it works

1. The user asks a question in the command-line app or the web GUI.
2. The **agent node** (an LLM: Gemini, or Groq as a backup) reads the system prompt, the conversation and earlier tool results, then either calls tools, asks the user for missing information, or writes the final answer.
3. The **tools node** runs the chosen tools and returns their results to the LLM as JSON.
4. A **conditional edge** loops back to the agent until it answers, or sends it to the **finalize node** when the 5-iteration limit is reached.
5. Every iteration is printed and saved to `logs/`.

| Tool | Technology | Answers questions like |
| --- | --- | --- |
| `predict_diabetes_risk` | XGBoost + scikit-learn preprocessing | "I'm 50, BMI 33, HbA1c 7%, glucose 160. Am I at risk?" |
| `search_health_docs` | our MiniLM embeddings + cosine similarity, stored in ChromaDB (20 CDC / NIH / WHO / ADA pages) | "How can I prevent prediabetes?" |
| `query_knowledge_graph` | Neo4j Aura graph of conditions, risk factors, symptoms, tests, complications, prevention, treatments | "What does an HbA1c of 6.1% mean?" |

## Repository structure

```text
diabetes-risk-assessment/
├── data/output/            # preprocessor.joblib + clean / transformed train-test splits
├── docs/                   # 20 health documents (line 1 = title, line 2 = source URL)
├── diagrams/               # architecture diagram (PNG, SVG, Mermaid source)
├── logs/                   # test logs (test_*.jsonl, test_summary.md) and session logs
├── models/
│   ├── xgboostmodel.py     # trains the XGBoost model
│   └── model.joblib        # saved model
├── neo4j/
│   ├── seed.cypher         # creates the knowledge graph
│   └── views.cypher        # readable views of the graph for the Aura Query tool
├── scripts/
│   ├── preprocessing.py    # clean, split, build and save the preprocessor
│   ├── build_vector_db.py  # chunk + embed docs/ into ChromaDB
│   ├── seed_graph.py       # load seed.cypher into Neo4j + link facts to their sources
│   ├── run_tests.py        # runs the 8 test scenarios and saves their logs
│   └── check_neo4j.py      # step-by-step Neo4j connection check
├── src/
│   ├── config.py           # paths, LLM choice, MAX_ITERATIONS = 5
│   ├── ml_tool.py          # ML tool
│   ├── embeddings.py       # text embeddings + cosine similarity (all-MiniLM-L6-v2)
│   ├── vector_tool.py      # ChromaDB tool
│   ├── graph_tool.py       # Neo4j tool (10 fixed query types)
│   ├── tools.py            # the 3 functions wrapped as LangChain tools
│   ├── prompts.py          # system prompt and finalize prompt
│   ├── agent.py            # LangGraph workflow
│   ├── app.py              # command-line interface
│   └── GUI.py              # Streamlit web interface
├── .env.example
└── requirements.txt
```

## Setup

**Requirements:** Python 3.10–3.12, Git, a free Google AI Studio API key (Gemini), and a free Neo4j AuraDB instance.

```bash
git clone https://github.com/team2601/diabetes-risk-assessment.git
cd diabetes-risk-assessment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in. `.env` is ignored by Git and must never be committed.

```text
LLM_PROVIDER=gemini            # or groq
GOOGLE_API_KEY=...
GROQ_API_KEY=...               # only needed with LLM_PROVIDER=groq
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=...
NEO4J_PASSWORD=...
```

**Neo4j AuraDB Free:** create an instance at [console.neo4j.io](https://console.neo4j.io), download the credentials file when it is created (the password is shown only once), and invite teammates from **Users → Invite user**. Free instances pause after 3 days without use; press **Resume** in the console before running the project.

All commands below are run from the repository root.

## Build the tools

The model file and preprocessor are already in the repository, so steps 1–2 are only needed to retrain. Steps 3–4 are needed once per machine / database.

| Step | Command | Result |
| --- | --- | --- |
| 1. Preprocess the dataset | `python scripts/preprocessing.py` | `data/output/preprocessor.joblib` + 4 CSV splits |
| 2. Train the model | `python models/xgboostmodel.py` | `models/model.joblib` + test metrics |
| 3. Build the vector database | `python -m scripts.build_vector_db` | chunks embedded with `src/embeddings.py` and stored in `chroma_db/` (`diabetes_docs`, cosine) |
| 4. Seed the knowledge graph | `python -m scripts.seed_graph` | graph in Neo4j Aura + checks ("all checks passed") |

Step 1 needs the Kaggle file `diabetes_prediction_dataset.csv` in `data/`. `chroma_db/` is not stored in Git; step 3 rebuilds it from `docs/` in under a minute (the first run downloads the 80 MB embedding model).

Check each tool on its own:

```bash
python -m src.ml_tool        # 3 predictions + 4 handled input errors
python -m src.embeddings     # vectors + similarity scores for 3 example sentences
python -m src.vector_tool    # passages with titles, source URLs and similarity
python -m src.graph_tool     # every query type + not_found / error cases
python -m src.tools          # the 3 tool schemas the LLM sees + one call each
```

## Run the assistant

**Command line**

```bash
python -m src.app
```

Type a question; `new` starts a new conversation, `quit` exits. Each iteration is printed (number, action, tool, input, output) and every turn is saved to `logs/session_<date>_<time>.jsonl`.

**Web GUI**

```bash
streamlit run src/GUI.py      # or: python -m streamlit run src/GUI.py
```

Opens at http://localhost:8501 with a quick risk-check form, example questions, a colour-coded risk card, and an **Agent steps** panel under every answer. GUI turns are saved to `logs/gui_session_<date>_<time>.jsonl`.

**Example questions**

- *What are the symptoms of type 2 diabetes?*
- *I am 50, my BMI is 33, my HbA1c is 7.0% and my blood glucose is 160 mg/dL. Am I at risk?*
- *What does an HbA1c of 6.1% mean?*
- *How can I stop prediabetes from turning into diabetes?*

## The three tools

All tools return JSON with a `status` field (`ok`, `error`, `not_found`, `no_results`) and never raise exceptions to the agent.

### `predict_diabetes_risk` (`src/ml_tool.py`)

| Input | Required | Valid values |
| --- | --- | --- |
| `age` | yes | 1–120 years |
| `bmi` | yes | 10–100 kg/m² |
| `hba1c` | yes | 3–20 % |
| `blood_glucose` | yes | 40–600 mg/dL |
| `gender` | no | Female, Male, Other |
| `hypertension`, `heart_disease` | no | yes / no |
| `smoking_history` | no | never, former, current, not current, ever, No Info |

Missing optional inputs are filled by the saved preprocessor (most frequent value) and listed in `imputed_features`. Output: `risk_probability`, `risk_category` (low < 0.30 ≤ moderate ≤ 0.60 < high), `imputed_features`, `inputs_used`.

### `search_health_docs` (`src/vector_tool.py`)

Input: `query` (text), `k` (1–5, default 3). Output: the closest passages with `title`, `source_url` and `similarity` (cosine, 0–1).

Embedding and similarity are written out in [`src/embeddings.py`](src/embeddings.py) instead of being left to ChromaDB:

| Step | Where | What happens |
| --- | --- | --- |
| Chunk | `scripts/build_vector_db.py` | each document is split into 700-character chunks with 100-character overlap |
| Embed | `embed_texts()` | every chunk becomes a 384-number vector with **all-MiniLM-L6-v2** (ONNX, CPU), normalized to length 1 |
| Store | `collection.add(..., embeddings=...)` | ChromaDB stores our vectors in a cosine-distance index |
| Search | `embed_query()` + `collection.query(query_embeddings=...)` | the question is embedded the same way; ChromaDB returns the nearest chunks |
| Score | `cosine_similarity()` | similarity = (q · d) / (\|q\| \|d\|), computed in NumPy; results sorted by it |

It is the same model ChromaDB used automatically before, so the stored vectors and the ranking of results are unchanged. `python -m src.embeddings` shows the vectors and similarity scores for three example sentences; `build_vector_db.py` ends with a self-check that a chunk searched by its own text comes back first with similarity 1.0.

### `query_knowledge_graph` (`src/graph_tool.py`)

Input: `entity` + `query_type`. The LLM chooses from 10 fixed, parameterised Cypher queries; it never writes Cypher itself.

| `query_type` | `entity` | Returns |
| --- | --- | --- |
| `overview`, `risk_factors`, `symptoms`, `screening_tests`, `complications`, `prevention`, `treatments`, `progression` | a condition (Prediabetes, Type 1 / Type 2 / Gestational Diabetes, Insulin Resistance; aliases like "t2d" work) | facts about that condition |
| `model_feature` | an ML input (`hba1c`, `bmi`, `blood_glucose`, `hypertension`, …) | ranges, linked conditions and prevention for that input |
| `related` | any node name | all directly connected nodes |

The graph has 60 nodes (5 conditions, 14 risk factors, 14 symptoms, 7 tests, 9 complications, 7 prevention steps, 4 treatments) plus 20 `Source` nodes. Every relationship stores the `docs/` file it came from, the same identifier ChromaDB stores, so both tools cite the same sources. `neo4j/views.cypher` has ready-made queries to view each part of the graph in the Aura console.

## The agent loop

Implemented in `src/agent.py` as a LangGraph `StateGraph`.

| Course requirement | Implementation |
| --- | --- |
| LLM node, tool node, conditional edges, state | `agent_node`, `tools_node`, `finalize_node`, `route_after_agent`, `AgentState` |
| State keeps messages, tool results and iteration count | `AgentState.messages`, `.iterations`, `.tool_log` |
| At most 5 iterations | `MAX_ITERATIONS = 5` in `src/config.py`; checked by `route_after_agent` |
| Each iteration: call a tool, ask the user, or answer | `call_tool` / `ask_user` / `final_answer` actions in the log |
| No fixed tool order; may stop early | the LLM chooses; test 1 finishes in 2 iterations, test 7 uses all 5 |
| Tool results returned as JSON | every tool returns `json.dumps(...)` |
| Invalid input and tool errors handled | validation in the tools; `tools_node` turns exceptions and unknown tools into JSON errors |
| Final answer at the limit states what was found and what is unresolved | `finalize_node` + `FINALIZE_PROMPT` |
| Every iteration logged | `tool_log` → printed by `app.py` / shown in the GUI / saved to `logs/*.jsonl` |
| Answers based only on tool results | system prompt rules in `src/prompts.py`; sources cited in every answer |

## Machine learning model

- **Dataset:** Kaggle *Diabetes prediction dataset*, 100,000 records, 8 features (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`), target `diabetes`.
- **Preprocessing** (`scripts/preprocessing.py`): duplicate rows removed (96,146 rows remain), text values standardised, impossible values treated as missing, stratified 80/20 split (76,916 train / 19,230 test, 8.8% diabetic in both), median imputation + scaling for numbers, most-frequent imputation for yes/no columns, most-frequent imputation + one-hot encoding for categories (15 features after preprocessing). Fitted on the training set only.
- **Model** (`models/xgboostmodel.py`): `XGBClassifier(random_state=42)` trained on the transformed training set.
- **Test-set results** (19,230 test records, printed by `python models/xgboostmodel.py`):

| Class | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| 0 (no diabetes) | 0.97 | 1.00 | 0.98 | 17,534 |
| 1 (diabetes) | 0.95 | 0.70 | 0.81 | 1,696 |
| **Accuracy** | | | **0.97** | 19,230 |
| Macro average | 0.96 | 0.85 | 0.90 | 19,230 |

Accuracy is high mainly because 91% of the records are non-diabetic. The more useful number is recall for class 1: the model finds 70% of the diabetic cases, and when it says "diabetes" it is right 95% of the time.

Model accuracy is not graded in this course; the model's role is to be a working tool for the agent.

## Test results

`python -m scripts.run_tests` runs 8 scenarios against the real agent, saves one log per scenario in `logs/`, checks each one automatically and writes `logs/test_summary.md`.

| # | Scenario | What it shows | Iterations | Tools called | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | Symptoms of type 2 diabetes | one fitting tool, stops early | 2 | graph | PASS |
| 2 | Preventing prediabetes | document search with cited sources | 2 | docs | PASS |
| 3 | Full risk question (50, BMI 33, HbA1c 7%, glucose 160) | several tools in one iteration | 2 | ML, graph, docs | PASS |
| 4 | Risk question with missing values, then the values | asks the user, then continues | 1 + 4 | ML, graph ×2, docs | PASS |
| 5 | BMI = 500 | invalid input handled, user asked to correct it | 2 | ML (error) | PASS |
| 6 | Risk question with Neo4j unavailable (simulated) | tool failure handled, answer from the other tools | 2 | ML, graph ×2 (error), docs | PASS |
| 7 | Six steps requested one at a time | stops at 5 iterations, lists unresolved steps | 5 | ML, graph ×3, docs (skipped) | PASS |
| 8 | "What is the capital of France?" | declines, no tool calls | 1 | none | PASS |

Full logs: `logs/test_01_*.jsonl` … `logs/test_08_*.jsonl`. Each line holds the question, every iteration (action, tool, input, output) and the final answer.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `No module named 'src'` | Run commands from the repository root, not from inside `src/`. |
| `No module named 'xgboost'` | `python -m pip install -r requirements.txt` with the virtual environment active. |
| `Collection [diabetes_docs] does not exist` | Build the vector database: `python -m scripts.build_vector_db`. |
| `Failed to DNS resolve address ...databases.neo4j.io` | The Aura instance is paused: press **Resume** in the console and wait for "Running". |
| `Unable to retrieve routing information` | Run `python -m scripts.check_neo4j`; it checks DNS, port 7687, TLS and login, and says what to change (often another network, or `neo4j+ssc://` when an antivirus intercepts TLS). |
| LLM `404` / model not found | Change the model name in `src/config.py` or set `LLM_PROVIDER=groq`. |

## Limitations

- **Dataset:** the Kaggle dataset does not state where its records come from, so results may not reflect a real population.
- **Model behaviour:** HbA1c and blood glucose almost decide the label in this dataset, so the model gives near-0% or near-100% results and estimates *having* diabetes, not prediabetes. Example: HbA1c 6.0% gives a ~0% model score although 6.0% is in the prediabetes range. The agent and GUI therefore show the HbA1c range from the knowledge graph next to the model result.
- **Knowledge scope:** the documents and the graph cover 20 public pages only; questions outside them get "not found" instead of a guess.
- **LLM:** the language model can still misread a tool result. JSON results, the system prompt rules and the per-iteration logs reduce this risk and make every answer checkable.
- **Not medical advice:** the assistant does not diagnose or treat. Always consult a doctor.
