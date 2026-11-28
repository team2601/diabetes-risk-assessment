"""
Seed the Neo4j knowledge graph.

Run from the repo root:   python -m scripts.seed_graph

1. Runs every statement in neo4j/seed.cypher (wipes the graph first, so it is safe to re-run)
2. Creates one Source node per file in docs/ (same title + URL that ChromaDB stores)
3. Links every node to the Source files its facts come from (DESCRIBED_IN)
4. Checks the result: counts, missing sources, nodes with no relationships
"""

from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
import os

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

SEED_FILE = ROOT / "neo4j" / "seed.cypher"
DOCS_DIR = ROOT / "docs"


def load_statements() -> list:
    """Split seed.cypher on ';' and drop comment-only chunks."""
    text = SEED_FILE.read_text(encoding="utf-8")
    statements = []
    for chunk in text.split(";"):
        code = "\n".join(line for line in chunk.splitlines()
                         if not line.strip().startswith("//")).strip()
        if code:
            statements.append(code)
    return statements


def load_sources() -> list:
    """docs/<id>.txt -> {id, title, url}. Line 1 = title, line 2 = URL."""
    sources = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) >= 2:
            sources.append({"id": path.stem, "title": lines[0].strip(), "url": lines[1].strip()})
    return sources


CREATE_SOURCES = """
UNWIND $sources AS row
MERGE (s:Source {id: row.id})
SET s.title = row.title, s.url = row.url
"""

LINK_SOURCES = """
MATCH (a)-[r]->(b)
WHERE r.source IS NOT NULL
MATCH (s:Source {id: r.source})
MERGE (a)-[:DESCRIBED_IN]->(s)
MERGE (b)-[:DESCRIBED_IN]->(s)
"""

LINK_CONDITION_SOURCES = """
MATCH (c:Condition) WHERE c.source IS NOT NULL
MATCH (s:Source {id: c.source})
MERGE (c)-[:DESCRIBED_IN]->(s)
"""

CHECK_MISSING_SOURCES = """
MATCH ()-[r]->() WHERE r.source IS NOT NULL
OPTIONAL MATCH (s:Source {id: r.source})
WITH r, s WHERE s IS NULL
RETURN DISTINCT r.source AS missing
"""

CHECK_ORPHANS = """
MATCH (n) WHERE NOT n:Source AND NOT (n)--()
RETURN labels(n)[0] AS label, n.name AS name
"""

COUNT_LABELS = """
MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count ORDER BY label
"""


def main() -> None:
    statements = load_statements()
    sources = load_sources()
    print(f"{len(statements)} Cypher statements, {len(sources)} source files in docs/")

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )
    driver.verify_connectivity()

    with driver.session() as session:
        for i, stmt in enumerate(statements, start=1):
            try:
                session.run(stmt).consume()
            except Exception as e:
                first_line = stmt.splitlines()[0][:80]
                raise SystemExit(f"Statement {i} failed ({first_line} ...):\n{e}")

        session.run(CREATE_SOURCES, sources=sources).consume()
        session.run(LINK_SOURCES).consume()
        session.run(LINK_CONDITION_SOURCES).consume()

        print("\nNodes per label:")
        for row in session.run(COUNT_LABELS):
            print(f"  {row['label']:<14} {row['count']}")
        rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print(f"  relationships  {rels}")

        missing = session.run(CHECK_MISSING_SOURCES).value()
        orphans = session.run(CHECK_ORPHANS).data()

    driver.close()

    problems = False
    if missing:
        problems = True
        print(f"\nWARNING: relationships cite files that are not in docs/: {missing}")
    if orphans:
        problems = True
        print("\nWARNING: nodes with no relationships (check names in seed.cypher):")
        for o in orphans:
            print(f"  {o['label']}: {o['name']}")
    print("\nGraph seeded" + (" with warnings." if problems else " and all checks passed."))


if __name__ == "__main__":
    main()
