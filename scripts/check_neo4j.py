"""
Diagnose a Neo4j Aura connection problem step by step.

Run from the repo root:   python -m scripts.check_neo4j

Checks, in order:
  1. .env values are loaded
  2. DNS: the instance address resolves
  3. TCP: port 7687 is reachable (firewall / network)
  4. TLS: a secure connection can be opened (antivirus / proxy)
  5. Driver: connect with neo4j+s:// and with neo4j+ssc://, and run a query
Prints the root cause of every failure, not just the last line.
"""

import os
import socket
import ssl
from urllib.parse import urlparse

from neo4j import GraphDatabase

import src.config  # noqa: F401  (loads .env from the repo root)

PORT = 7687


def root_cause(exc: BaseException) -> str:
    """Walk the exception chain and show every cause."""
    parts = []
    while exc is not None:
        parts.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__
    return "\n      caused by: ".join(parts)


def main() -> None:
    uri = os.getenv("NEO4J_URI", "")
    user = os.getenv("NEO4J_USERNAME", "")
    password = os.getenv("NEO4J_PASSWORD", "")

    print("1. .env values")
    print(f"   NEO4J_URI      = {uri!r}")
    print(f"   NEO4J_USERNAME = {user!r}")
    print(f"   NEO4J_PASSWORD = {'set (' + str(len(password)) + ' characters)' if password else 'MISSING'}")
    host = urlparse(uri).hostname
    if not host:
        print("   PROBLEM: NEO4J_URI is empty or badly written. "
              "It should look like neo4j+s://xxxxxxxx.databases.neo4j.io")
        return
    if uri != uri.strip() or password != password.strip():
        print("   PROBLEM: a value has spaces at the start or end. Remove them in .env")

    print(f"\n2. DNS lookup of {host}")
    try:
        ip = socket.gethostbyname(host)
        print(f"   OK -> {ip}")
    except OSError as e:
        print(f"   FAILED: {e}")
        print("   -> The instance is probably PAUSED. Resume it at console.neo4j.io and wait until 'Running'.")
        return

    print(f"\n3. TCP connection to port {PORT}")
    try:
        with socket.create_connection((host, PORT), timeout=10):
            print("   OK")
    except OSError as e:
        print(f"   FAILED: {e}")
        print("   -> This network blocks port 7687. Try a phone hotspot or another network.")
        return

    print("\n4. TLS (secure) connection")
    try:
        context = ssl.create_default_context()
        with socket.create_connection((host, PORT), timeout=10) as raw:
            with context.wrap_socket(raw, server_hostname=host) as tls:
                issuer = dict(x[0] for x in tls.getpeercert()["issuer"])
                print(f"   OK -> certificate issued by: {issuer.get('organizationName', issuer)}")
    except ssl.SSLError as e:
        print(f"   FAILED: {e}")
        print("   -> Something (often an antivirus or proxy) is intercepting the secure connection.")
        print("      Try NEO4J_URI=neo4j+ssc://... in .env (step 5 tests it).")
    except OSError as e:
        print(f"   FAILED: {e}")

    print("\n5. Neo4j driver")
    for scheme in ("neo4j+s", "neo4j+ssc"):
        test_uri = f"{scheme}://{host}"
        try:
            with GraphDatabase.driver(test_uri, auth=(user, password),
                                      connection_timeout=15) as driver:
                driver.verify_connectivity()
                count = driver.execute_query("MATCH (n) RETURN count(n) AS c").records[0]["c"]
            print(f"   {scheme}://  OK -> graph has {count} nodes")
        except Exception as e:  # show the full chain, the real reason is usually inside
            print(f"   {scheme}://  FAILED")
            print(f"      {root_cause(e)}")

    print("\nIf neo4j+s fails but neo4j+ssc works: set NEO4J_URI=neo4j+ssc://... in .env")
    print("If both fail with AuthError: the username or password in .env is wrong")


if __name__ == "__main__":
    main()
"""
Diagnose a Neo4j Aura connection problem step by step.

Run from the repo root:   python -m scripts.check_neo4j

Checks, in order:
  1. .env values are loaded
  2. DNS: the instance address resolves
  3. TCP: port 7687 is reachable (firewall / network)
  4. TLS: a secure connection can be opened (antivirus / proxy)
  5. Driver: connect with neo4j+s:// and with neo4j+ssc://, and run a query
Prints the root cause of every failure, not just the last line.
"""

import os
import socket
import ssl
from urllib.parse import urlparse

from neo4j import GraphDatabase

import src.config  # noqa: F401  (loads .env from the repo root)

PORT = 7687


def root_cause(exc: BaseException) -> str:
    """Walk the exception chain and show every cause."""
    parts = []
    while exc is not None:
        parts.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__
    return "\n      caused by: ".join(parts)


def main() -> None:
    uri = os.getenv("NEO4J_URI", "")
    user = os.getenv("NEO4J_USERNAME", "")
    password = os.getenv("NEO4J_PASSWORD", "")

    print("1. .env values")
    print(f"   NEO4J_URI      = {uri!r}")
    print(f"   NEO4J_USERNAME = {user!r}")
    print(f"   NEO4J_PASSWORD = {'set (' + str(len(password)) + ' characters)' if password else 'MISSING'}")
    host = urlparse(uri).hostname
    if not host:
        print("   PROBLEM: NEO4J_URI is empty or badly written. "
              "It should look like neo4j+s://xxxxxxxx.databases.neo4j.io")
        return
    if uri != uri.strip() or password != password.strip():
        print("   PROBLEM: a value has spaces at the start or end. Remove them in .env")

    print(f"\n2. DNS lookup of {host}")
    try:
        ip = socket.gethostbyname(host)
        print(f"   OK -> {ip}")
    except OSError as e:
        print(f"   FAILED: {e}")
        print("   -> The instance is probably PAUSED. Resume it at console.neo4j.io and wait until 'Running'.")
        return

    print(f"\n3. TCP connection to port {PORT}")
    try:
        with socket.create_connection((host, PORT), timeout=10):
            print("   OK")
    except OSError as e:
        print(f"   FAILED: {e}")
        print("   -> This network blocks port 7687. Try a phone hotspot or another network.")
        return

    print("\n4. TLS (secure) connection")
    try:
        context = ssl.create_default_context()
        with socket.create_connection((host, PORT), timeout=10) as raw:
            with context.wrap_socket(raw, server_hostname=host) as tls:
                issuer = dict(x[0] for x in tls.getpeercert()["issuer"])
                print(f"   OK -> certificate issued by: {issuer.get('organizationName', issuer)}")
    except ssl.SSLError as e:
        print(f"   FAILED: {e}")
        print("   -> Something (often an antivirus or proxy) is intercepting the secure connection.")
        print("      Try NEO4J_URI=neo4j+ssc://... in .env (step 5 tests it).")
    except OSError as e:
        print(f"   FAILED: {e}")

    print("\n5. Neo4j driver")
    for scheme in ("neo4j+s", "neo4j+ssc"):
        test_uri = f"{scheme}://{host}"
        try:
            with GraphDatabase.driver(test_uri, auth=(user, password),
                                      connection_timeout=15) as driver:
                driver.verify_connectivity()
                count = driver.execute_query("MATCH (n) RETURN count(n) AS c").records[0]["c"]
            print(f"   {scheme}://  OK -> graph has {count} nodes")
        except Exception as e:  # show the full chain, the real reason is usually inside
            print(f"   {scheme}://  FAILED")
            print(f"      {root_cause(e)}")

    print("\nIf neo4j+s fails but neo4j+ssc works: set NEO4J_URI=neo4j+ssc://... in .env")
    print("If both fail with AuthError: the username or password in .env is wrong")


if __name__ == "__main__":
    main()
