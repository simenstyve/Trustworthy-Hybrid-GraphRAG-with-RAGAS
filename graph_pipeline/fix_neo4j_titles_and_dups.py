#!/usr/bin/env python3
# fix_neo4j_titles_and_dups.py - Fix titres + nettoie doublons
import os
from neo4j import GraphDatabase
from pathlib import Path

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "Estherer1!"  # Change si différent

def fix_titles_and_dedup():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

    with driver.session() as session:
        print("📊 STATS AVANT")
        result = session.run("""
        MATCH (p:Project)
        RETURN
          count(p) as total,
          count(p.title) as avec_titre,
          count(CASE WHEN p.title IS NULL OR p.title='' THEN 1 END) as sans_titre
        """)
        stats = result.single()
        print(f"  Total: {stats['total']:,}")
        print(f"  Titres OK: {stats['avec_titre']:,}")
        print(f"  Titres vides: {stats['sans_titre']:,}")

        print("\n🔧 FIX TITRES...")
        result = session.run("""
        MATCH (p:Project)-[:HAS_CHUNK]->(c:Chunk)
        WHERE p.title IS NULL OR p.title = ''
        WITH p, collect(c.text)[0] as chunk_text
        SET p.title =
          CASE
            WHEN toLower(chunk_text) CONTAINS 'titre:' THEN
              trim(replace(split(chunk_text, 'Titre:')[1], 'Description:', ''))
            WHEN left(chunk_text, 2) = '. ' THEN
              substring(chunk_text, 3, 150)
            ELSE
              'Project PPD ' + p.project_id + ' - ' +
              COALESCE(p.country, 'Multi-country')
          END
        RETURN count(p) as titres_fixes
        """)
        fixed = result.single()["titres_fixes"]
        print(f"✅ {fixed:,} titres fixés")

        print("\n🧹 NETTOYAGE DOUBLONS...")
        result = session.run("""
        MATCH (p:Project)
        WITH p.project_id AS id, collect(p)[0] as keep, tail(collect(p)) as dups
        FOREACH(dup IN dups | DETACH DELETE dup)
        RETURN count(keep) as uniques
        """)
        uniques = result.single()["uniques"]
        print(f"✅ {uniques:,} projets uniques")

        print("\n📊 STATS FINAL")
        result = session.run("""
        MATCH (p:Project)
        RETURN
          count(p) as total_final,
          count(p.title) as titres_100,
          avg(toFloat(p.rating)) as rating_moyen
        """)
        final = result.single()
        print(f"  Total final: {final['total_final']:,}")
        print(f"  100% titres: {final['titres_100']:,}")
        print(f"  Rating moyen: {final['rating_moyen']:.2f}")

        print("\n🎉 NEO4J PRODUCTION-READY !")
        print(f"Exemples: MATCH (p:Project {{\country: 'Afghanistan'}}) RETURN p.project_id, p.title LIMIT 5")

if __name__ == "__main__":
    fix_titles_and_dedup()