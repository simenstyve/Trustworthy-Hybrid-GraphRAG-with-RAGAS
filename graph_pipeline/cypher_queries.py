# graph_pipeline/cypher_queries.py

from __future__ import annotations

# ================================
# SCHEMA
# ================================

CREATE_CONSTRAINTS = [
    "CREATE CONSTRAINT project_id_unique IF NOT EXISTS FOR (p:Project) REQUIRE p.project_id IS UNIQUE",
    "CREATE CONSTRAINT country_name_unique IF NOT EXISTS FOR (c:Country) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT sector_name_unique IF NOT EXISTS FOR (s:Sector) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT donor_name_unique IF NOT EXISTS FOR (d:Donor) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (ch:Chunk) REQUIRE ch.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT evidence_id_unique IF NOT EXISTS FOR (e:Evidence) REQUIRE e.evidence_id IS UNIQUE",
    "CREATE FULLTEXT INDEX evidenceTextIndex IF NOT EXISTS FOR (e:Evidence) ON EACH [e.text]",
    "CREATE CONSTRAINT risk_label_unique IF NOT EXISTS FOR (r:Risk) REQUIRE r.normalized_label IS UNIQUE",
]

CREATE_INDEXES = [
    "CREATE INDEX project_title_idx IF NOT EXISTS FOR (p:Project) ON (p.title)",
    "CREATE INDEX project_country_idx IF NOT EXISTS FOR (p:Project) ON (p.country)",
    "CREATE INDEX project_sector_idx IF NOT EXISTS FOR (p:Project) ON (p.sector)",
    "CREATE INDEX project_donor_idx IF NOT EXISTS FOR (p:Project) ON (p.donor)",
    "CREATE INDEX chunk_text_idx IF NOT EXISTS FOR (ch:Chunk) ON (ch.chunk_index)",
    "CREATE INDEX risk_label_idx IF NOT EXISTS FOR (r:Risk) ON (r.normalized_label)",
    "CREATE FULLTEXT INDEX evidenceTextIndex IF NOT EXISTS FOR (e:Evidence) ON EACH [e.text]",
    "CREATE INDEX evidence_severity_idx IF NOT EXISTS FOR (e:Evidence) ON (e.severity)",
    "CREATE INDEX project_eval_year_idx IF NOT EXISTS FOR (p:Project) ON (p.eval_year)",
    "CREATE INDEX project_start_year_idx IF NOT EXISTS FOR (p:Project) ON (p.start_year)",
]


UPSERT_PROJECTS_QUERY = """
UNWIND $rows AS row

WITH
    row,

    trim(toString(row.project_id)) AS clean_id,

    CASE
        WHEN row.country IS NOT NULL
            AND trim(toString(row.country)) <> ''
            AND toLower(trim(toString(row.country))) <> 'nan'
        THEN trim(toString(row.country))
        ELSE NULL
    END AS clean_country,

    CASE
        WHEN row.sector IS NOT NULL
            AND trim(toString(row.sector)) <> ''
            AND toLower(trim(toString(row.sector))) <> 'nan'
        THEN trim(toString(row.sector))
        ELSE NULL
    END AS clean_sector,

    CASE
        WHEN row.donor IS NOT NULL
            AND trim(toString(row.donor)) <> ''
            AND toLower(trim(toString(row.donor))) <> 'nan'
        THEN trim(toString(row.donor))
        ELSE NULL
    END AS clean_donor,

    CASE
        WHEN row.title IS NOT NULL
            AND trim(toString(row.title)) <> ''
            AND toLower(trim(toString(row.title))) <> 'nan'
        THEN trim(toString(row.title))

        WHEN row.project_title IS NOT NULL
            AND trim(toString(row.project_title)) <> ''
            AND toLower(trim(toString(row.project_title))) <> 'nan'
        THEN trim(toString(row.project_title))

        ELSE 'Project ' + trim(toString(row.project_id))
    END AS clean_title,

    CASE
        WHEN row.status IS NOT NULL
            AND trim(toString(row.status)) <> ''
            AND toLower(trim(toString(row.status))) <> 'nan'
        THEN trim(toString(row.status))
        ELSE NULL
    END AS clean_status,

    CASE
        WHEN row.eval_year IS NOT NULL
            AND trim(toString(row.eval_year)) <> ''
            AND toLower(trim(toString(row.eval_year))) <> 'nan'
        THEN toInteger(row.eval_year)
        ELSE NULL
    END AS clean_eval_year,

    CASE
        WHEN row.start_year IS NOT NULL
            AND trim(toString(row.start_year)) <> ''
            AND toLower(trim(toString(row.start_year))) <> 'nan'
        THEN toInteger(row.start_year)
        ELSE NULL
    END AS clean_start_year,

    CASE
        WHEN row.usd_commitment IS NOT NULL
            AND trim(toString(row.usd_commitment)) <> ''
            AND toLower(trim(toString(row.usd_commitment))) <> 'nan'
        THEN toFloat(row.usd_commitment)
        ELSE NULL
    END AS clean_usd_commitment,

    CASE
        WHEN row.chunk_count IS NOT NULL
            AND trim(toString(row.chunk_count)) <> ''
            AND toLower(trim(toString(row.chunk_count))) <> 'nan'
        THEN toInteger(row.chunk_count)
        ELSE NULL
    END AS clean_chunk_count,

    CASE
        WHEN row.rating IS NOT NULL
            AND trim(toString(row.rating)) <> ''
            AND toLower(trim(toString(row.rating))) <> 'nan'
        THEN toFloat(row.rating)
        ELSE NULL
    END AS clean_rating

MERGE (p:Project {project_id: clean_id})

ON CREATE SET
    p.created_at = datetime()

SET
    p.title = clean_title,
    p.country = clean_country,
    p.sector = clean_sector,
    p.donor = clean_donor,
    p.status = clean_status,

    p.rating = coalesce(
        clean_rating,
        p.rating,
        0.0
    ),

    p.eval_year = coalesce(
        clean_eval_year,
        p.eval_year
    ),

    p.start_year = coalesce(
        clean_start_year,
        p.start_year
    ),

    p.usd_commitment = coalesce(
        clean_usd_commitment,
        p.usd_commitment
    ),

    p.chunk_count = coalesce(
        clean_chunk_count,
        p.chunk_count
    ),

    p.source_row_id = coalesce(
        trim(toString(row.source_row_id)),
        p.source_row_id
    ),

    p.updated_at = datetime()

WITH
    p,
    clean_country,
    clean_sector,
    clean_donor

FOREACH (_ IN CASE
    WHEN clean_country IS NOT NULL
    THEN [1]
    ELSE []
END |

    MERGE (c:Country {
        name: clean_country
    })

    MERGE (p)-[:LOCATED_IN]->(c)
)

FOREACH (_ IN CASE
    WHEN clean_sector IS NOT NULL
    THEN [1]
    ELSE []
END |

    MERGE (s:Sector {
        name: clean_sector
    })

    MERGE (p)-[:BELONGS_TO]->(s)
)

FOREACH (_ IN CASE
    WHEN clean_donor IS NOT NULL
    THEN [1]
    ELSE []
END |

    MERGE (d:Donor {
        name: clean_donor
    })

    MERGE (d)-[:FUNDS]->(p)
)
"""


BUILD_RISK_EVIDENCE_GRAPH = """
MATCH (p:Project)-[:HAS_CHUNK]->(c:Chunk)

WITH
    p,
    c,
    toLower(coalesce(c.text, '')) AS txt

WHERE
       txt CONTAINS 'risk'
    OR txt CONTAINS 'delay'
    OR txt CONTAINS 'delays'
    OR txt CONTAINS 'governance'
    OR txt CONTAINS 'corruption'
    OR txt CONTAINS 'procurement'
    OR txt CONTAINS 'implementation'
    OR txt CONTAINS 'capacity'
    OR txt CONTAINS 'constraint'
    OR txt CONTAINS 'fiduciary'
    OR txt CONTAINS 'climate'
    OR txt CONTAINS 'flood'
    OR txt CONTAINS 'bottleneck'
    OR txt CONTAINS 'bottlenecks'
    OR txt CONTAINS 'challenge'
    OR txt CONTAINS 'challenges'
    OR txt CONTAINS 'issue'
    OR txt CONTAINS 'issues'
    OR txt CONTAINS 'failure'
    OR txt CONTAINS 'failures'

WITH
    p,
    c,
    txt,

    CASE
        WHEN txt CONTAINS 'procurement'
          OR txt CONTAINS 'contract'
        THEN 'procurement delays'

        WHEN txt CONTAINS 'governance'
          OR txt CONTAINS 'corruption'
          OR txt CONTAINS 'fiduciary'
        THEN 'governance weaknesses'

        WHEN txt CONTAINS 'capacity'
          OR txt CONTAINS 'implementation'
          OR txt CONTAINS 'management'
          OR txt CONTAINS 'coordination'
        THEN 'implementation capacity'

        WHEN txt CONTAINS 'climate'
          OR txt CONTAINS 'flood'
          OR txt CONTAINS 'environment'
          OR txt CONTAINS 'disaster'
        THEN 'environmental exposure'

        ELSE 'general operational risk'
    END AS normalized_label,

    CASE
        WHEN txt CONTAINS 'high risk'
          OR txt CONTAINS 'significant risk'
          OR txt CONTAINS 'serious risk'
          OR txt CONTAINS 'major risk'
          OR txt CONTAINS 'critical'
        THEN 'high'

        WHEN txt CONTAINS 'moderate risk'
          OR txt CONTAINS 'delay'
          OR txt CONTAINS 'delays'
          OR txt CONTAINS 'constraint'
          OR txt CONTAINS 'weakness'
        THEN 'medium'

        ELSE 'low'
    END AS severity

MERGE (r:Risk {
    normalized_label: normalized_label
})

ON CREATE SET
    r.created_at = datetime()

SET
    r.updated_at = datetime()

MERGE (e:Evidence {
    evidence_id:
        p.project_id
        + '_'
        + c.chunk_id
        + '_'
        + normalized_label
})

ON CREATE SET
    e.created_at = datetime()

SET
    e.text = substring(c.text, 0, 1500),
    e.project_id = p.project_id,
    e.chunk_id = c.chunk_id,
    e.chunk_index = c.chunk_index,

    e.country = p.country,
    e.sector = p.sector,
    e.donor = p.donor,

    e.rating = p.rating,
    e.eval_year = p.eval_year,

    e.risk_type = normalized_label,
    e.severity = severity,

    e.updated_at = datetime()

MERGE (p)-[:HAS_RISK]->(r)

MERGE (r)-[:SUPPORTED_BY]->(e)

MERGE (e)-[:FROM_CHUNK]->(c)

RETURN
    normalized_label,
    severity,
    count(DISTINCT e) AS evidence_count

ORDER BY evidence_count DESC
"""


# ================================
# UPSERT CHUNKS
# ================================

UPSERT_CHUNKS_QUERY = """
UNWIND $rows AS row

WITH
    row,
    trim(toString(row.project_id)) AS clean_project_id,

    CASE
        WHEN row.eval_year IS NULL
            OR trim(toString(row.eval_year)) = ''
            OR toLower(trim(toString(row.eval_year))) = 'nan'
        THEN NULL
        ELSE toInteger(row.eval_year)
    END AS clean_eval_year,

    CASE
        WHEN row.risk_type IS NULL
            OR trim(toString(row.risk_type)) = ''
            OR toLower(trim(toString(row.risk_type))) = 'nan'
        THEN NULL
        ELSE trim(toString(row.risk_type))
    END AS clean_risk_type,

    CASE
        WHEN row.severity IS NULL
            OR trim(toString(row.severity)) = ''
            OR toLower(trim(toString(row.severity))) = 'nan'
        THEN NULL
        ELSE trim(toString(row.severity))
    END AS clean_severity,

    CASE
        WHEN row.country IS NOT NULL
            AND trim(toString(row.country)) <> ''
            AND toLower(trim(toString(row.country))) <> 'nan'
        THEN trim(toString(row.country))
        ELSE NULL
    END AS clean_country,

    CASE
        WHEN row.sector IS NOT NULL
            AND trim(toString(row.sector)) <> ''
            AND toLower(trim(toString(row.sector))) <> 'nan'
        THEN trim(toString(row.sector))
        ELSE NULL
    END AS clean_sector,

    CASE
        WHEN row.donor IS NOT NULL
            AND trim(toString(row.donor)) <> ''
            AND toLower(trim(toString(row.donor))) <> 'nan'
        THEN trim(toString(row.donor))
        ELSE NULL
    END AS clean_donor,

    CASE
        WHEN row.source_doc IS NOT NULL
            AND trim(toString(row.source_doc)) <> ''
            AND toLower(trim(toString(row.source_doc))) <> 'nan'
        THEN trim(toString(row.source_doc))
        ELSE NULL
    END AS clean_source_doc,

    CASE
        WHEN row.section_title IS NOT NULL
            AND trim(toString(row.section_title)) <> ''
            AND toLower(trim(toString(row.section_title))) <> 'nan'
        THEN trim(toString(row.section_title))
        ELSE NULL
    END AS clean_section_title

MERGE (ch:Chunk {chunk_id: trim(toString(row.chunk_id))})

ON CREATE SET
    ch.created_at = datetime()

SET
    ch.project_id = clean_project_id,

    ch.text = coalesce(row.text, ''),

    ch.chunk_index = CASE
        WHEN row.chunk_index IS NULL
            OR trim(toString(row.chunk_index)) = ''
            OR toLower(trim(toString(row.chunk_index))) = 'nan'
        THEN ch.chunk_index
        ELSE toInteger(row.chunk_index)
    END,

    ch.country = clean_country,
    ch.sector = clean_sector,
    ch.donor = clean_donor,

    ch.source_doc = clean_source_doc,
    ch.section_title = clean_section_title,

    ch.eval_year = clean_eval_year,

    ch.risk_type = clean_risk_type,
    ch.severity = clean_severity,

    ch.page_num = CASE
        WHEN row.page_num IS NULL
            OR trim(toString(row.page_num)) = ''
            OR toLower(trim(toString(row.page_num))) = 'nan'
        THEN ch.page_num
        ELSE toInteger(row.page_num)
    END,

    ch.updated_at = datetime()

WITH
    ch,
    clean_project_id,
    clean_country,
    clean_sector,
    clean_donor

MATCH (p:Project {project_id: clean_project_id})

MERGE (p)-[:HAS_CHUNK]->(ch)

FOREACH (_ IN CASE WHEN clean_country IS NOT NULL THEN [1] ELSE [] END |
    MERGE (c:Country {name: clean_country})
    MERGE (ch)-[:CHUNK_LOCATED_IN]->(c)
)

FOREACH (_ IN CASE WHEN clean_sector IS NOT NULL THEN [1] ELSE [] END |
    MERGE (s:Sector {name: clean_sector})
    MERGE (ch)-[:CHUNK_BELONGS_TO]->(s)
)

FOREACH (_ IN CASE WHEN clean_donor IS NOT NULL THEN [1] ELSE [] END |
    MERGE (d:Donor {name: clean_donor})
    MERGE (ch)-[:CHUNK_MENTIONS_DONOR]->(d)
)
"""


# ================================
# ANALYTICAL QUERIES
# ================================

SEARCH_DONORS_BY_COUNTRY_SECTOR = """
MATCH (d:Donor)-[:FUNDS]->(p:Project)
OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
WHERE ($country IS NULL OR $country = '' OR toLower(coalesce(c.name, p.country, '')) CONTAINS toLower($country))
  AND ($sector IS NULL OR $sector = '' OR toLower(coalesce(s.name, p.sector, '')) CONTAINS toLower($sector))
RETURN
    d.name AS donor,
    count(DISTINCT p) AS project_count,
    collect(DISTINCT coalesce(s.name, p.sector)) AS sectors,
    collect(DISTINCT p.project_id)[0..5] AS sample_projects
ORDER BY project_count DESC, donor ASC
LIMIT $limit
"""

SEARCH_AVG_RATING_BY_COUNTRY = """
MATCH (p:Project)
OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
WHERE ($country IS NULL OR $country = '' OR toLower(coalesce(c.name, p.country, '')) CONTAINS toLower($country))
RETURN
    avg(p.rating) AS avg_rating,
    count(p) AS total_projects
"""

SEARCH_COUNT_PROJECTS = """
MATCH (p:Project)
OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)

WHERE
(
    $country IS NULL
    OR $country = ''
    OR toLower(coalesce(c.name, p.country, ''))
       CONTAINS toLower($country)
)

AND
(
    $sector IS NULL
    OR $sector = ''
    OR toLower(coalesce(s.name, p.sector, ''))
       CONTAINS toLower($sector)
)

AND
(
    $donors IS NULL
    OR size($donors) = 0
    OR toUpper(coalesce(d.name, p.donor, '')) IN $donors
)

RETURN count(DISTINCT p) AS total_count
"""


SEARCH_TOP_PROJECTS = """
MATCH (p:Project)

OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)

MATCH (d:Donor)-[:FUNDS]->(p)

WHERE
(
    $country IS NULL
    OR $country = ''
    OR toLower(coalesce(c.name, p.country, ''))
       CONTAINS toLower($country)
)

AND
(
    $donors IS NULL
    OR size($donors) = 0
    OR toUpper(d.name) IN $donors
)

RETURN
    p.project_id AS project_id,
    p.title AS title,
    p.rating AS rating,

    coalesce(c.name, p.country) AS country,
    coalesce(s.name, p.sector) AS sector,
    d.name AS donor

ORDER BY
    p.rating DESC,
    p.title ASC

LIMIT $limit
"""



SEARCH_PROJECT_RELATIONS_QUERY = """
MATCH (p:Project)
WHERE toString(p.project_id) = toString($project_id)

OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)

RETURN
    p.project_id AS project_id,
    p.title AS title,
    p.rating AS rating,

    coalesce(c.name, p.country) AS country,
    coalesce(s.name, p.sector) AS sector,
    coalesce(d.name, p.donor) AS donor,

    p.status AS status,

    collect(DISTINCT coalesce(c.name, p.country)) AS countries,
    collect(DISTINCT coalesce(s.name, p.sector)) AS sectors,
    collect(DISTINCT coalesce(d.name, p.donor)) AS donors

LIMIT 1
"""

SEARCH_COUNTRY_DONOR_RISK_QUERY = """
MATCH (d:Donor)-[:FUNDS]->(p:Project)
MATCH (p)-[:LOCATED_IN]->(c:Country)
MATCH (p)-[:HAS_CHUNK]->(ch:Chunk)

WHERE
(
    toLower(ch.text) CONTAINS 'risk'
    OR toLower(ch.text) CONTAINS 'delay'
    OR toLower(ch.text) CONTAINS 'governance'
    OR toLower(ch.text) CONTAINS 'corruption'
    OR toLower(ch.text) CONTAINS 'implementation'
)

RETURN
    c.name AS country,

    collect(DISTINCT d.name)[0..5] AS donors,

    count(DISTINCT p) AS project_count,

    collect(DISTINCT
        CASE
            WHEN toLower(ch.text) CONTAINS 'procurement'
                THEN 'procurement delays'

            WHEN toLower(ch.text) CONTAINS 'governance'
                THEN 'governance constraints'

            WHEN toLower(ch.text) CONTAINS 'implementation'
                THEN 'implementation bottlenecks'

            WHEN toLower(ch.text) CONTAINS 'corruption'
                THEN 'corruption exposure'

            ELSE 'operational risks'
        END
    )[0..5] AS risks

ORDER BY project_count DESC

LIMIT $limit
"""

SEARCH_PROJECTS_BY_DONOR_QUERY = """
MATCH (p:Project)

OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)

WHERE
(
    $donors IS NULL
    OR size($donors) = 0
    OR toUpper(coalesce(d.name, p.donor, '')) IN $donors
)

RETURN
    p.project_id AS project_id,
    p.title AS title,
    p.rating AS rating,

    coalesce(c.name, p.country) AS country,
    coalesce(s.name, p.sector) AS sector,
    coalesce(d.name, p.donor) AS donor,

    p.status AS status,

    collect(DISTINCT coalesce(c.name, p.country)) AS countries,
    collect(DISTINCT coalesce(s.name, p.sector)) AS sectors,
    collect(DISTINCT coalesce(d.name, p.donor)) AS donors

ORDER BY p.rating DESC, p.title ASC
LIMIT $limit
"""

PROJECT_RETURN = """
p.project_id AS project_id,
p.title AS title,
p.rating AS rating,

coalesce(c.name, p.country) AS country,
coalesce(s.name, p.sector) AS sector,
coalesce(d.name, p.donor) AS donor,

p.status AS status
"""


SEARCH_PROJECT_BY_ID = f"""
MATCH (p:Project)
WHERE toString(p.project_id) = toString($project_id)
OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)
RETURN {PROJECT_RETURN}
LIMIT 1
"""

COUNT_GRAPH_QUERY = """
RETURN
    count { MATCH (:Project) } AS projects,
    count { MATCH (:Chunk) } AS chunks,
    count { MATCH (:Donor) } AS donors,
    count { MATCH (:Country) } AS countries,
    count { MATCH (:Sector) } AS sectors
"""

SEARCH_PROJECTS_QUERY = """
MATCH (p:Project)

OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)

WHERE
    toLower(coalesce(p.title, '')) CONTAINS toLower($query)
    OR toLower(coalesce(s.name, p.sector, '')) CONTAINS toLower($query)
    OR toLower(coalesce(c.name, p.country, '')) CONTAINS toLower($query)
    OR toLower(coalesce(d.name, p.donor, '')) CONTAINS toLower($query)

RETURN
    p.project_id AS project_id,
    p.title AS title,
    p.rating AS rating,

    coalesce(c.name, p.country) AS country,
    coalesce(s.name, p.sector) AS sector,
    coalesce(d.name, p.donor) AS donor,

    p.status AS status

ORDER BY p.rating DESC, p.title ASC
LIMIT $limit
"""

CLEAR_GRAPH_QUERY = """
MATCH (n)
DETACH DELETE n
"""

GET_TOTAL_PROJECTS_BY_SECTOR = """
MATCH (p:Project)-[:BELONGS_TO]->(s:Sector)
WHERE toLower(s.name) CONTAINS toLower($sector)
RETURN count(p) AS total_count
"""


SEARCH_PROJECTS_BY_COUNTRY_QUERY = f"""
MATCH (p:Project)
OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)
WHERE ($country IS NULL OR trim($country) = '' OR toLower(coalesce(c.name, p.country, '')) CONTAINS toLower($country))
RETURN {PROJECT_RETURN}
ORDER BY p.rating DESC, p.title ASC
LIMIT $limit
"""

SEARCH_PROJECTS_BY_SECTOR_QUERY = f"""
MATCH (p:Project)
OPTIONAL MATCH (p)-[:LOCATED_IN]->(c:Country)
OPTIONAL MATCH (p)-[:BELONGS_TO]->(s:Sector)
OPTIONAL MATCH (d:Donor)-[:FUNDS]->(p)
WHERE ($sector IS NULL OR trim($sector) = '' OR toLower(coalesce(s.name, p.sector, '')) CONTAINS toLower($sector))
RETURN {PROJECT_RETURN}
ORDER BY p.rating DESC, p.title ASC
LIMIT $limit
"""

SEARCH_CHUNKS_FOR_PROJECT_QUERY = """
MATCH (p:Project)-[:HAS_CHUNK]->(ch:Chunk)
WHERE toString(p.project_id) = toString($project_id)

RETURN
    ch.chunk_id AS chunk_id,
    ch.chunk_index AS chunk_index,
    ch.text AS text,

    coalesce(ch.source_doc, '') AS source_doc,
    coalesce(ch.section_title, '') AS section_title,
    coalesce(ch.page_num, -1) AS page_num,

    coalesce(ch.country, '') AS country,
    coalesce(ch.sector, '') AS sector,
    coalesce(ch.donor, '') AS donor,

    coalesce(ch.eval_year, NULL) AS eval_year,

    coalesce(ch.risk_type, '') AS risk_type,
    coalesce(ch.severity, '') AS severity

ORDER BY coalesce(ch.chunk_index, 0) ASC
LIMIT $limit
"""


SEARCH_CHUNKS_BY_KEYWORD_QUERY = """
CALL db.index.fulltext.queryNodes(
    "chunkTextIndex",
    $query
)
YIELD node, score

RETURN
    node.chunk_id AS chunk_id,
    node.chunk_index AS chunk_index,
    node.text AS text,

    coalesce(node.source_doc, '') AS source_doc,
    coalesce(node.section_title, '') AS section_title,
    coalesce(node.page_num, -1) AS page_num,

    coalesce(node.country, '') AS country,
    coalesce(node.sector, '') AS sector,
    coalesce(node.donor, '') AS donor,

    coalesce(node.eval_year, NULL) AS eval_year,

    coalesce(node.risk_type, '') AS risk_type,
    coalesce(node.severity, '') AS severity,

    score,

    node.created_at AS created_at,
    node.updated_at AS updated_at

ORDER BY score DESC
LIMIT $limit
"""


SEARCH_RISK_CHUNKS_QUERY = """
MATCH (e:Evidence)

WHERE
(
    $keywords IS NULL
    OR size($keywords) = 0
    OR ANY(keyword IN $keywords WHERE
        toLower(coalesce(e.text, ''))
        CONTAINS toLower(keyword)

        OR

        toLower(coalesce(e.risk_type, ''))
        CONTAINS toLower(keyword)
    )
)

AND
(
    $risk_type IS NULL
    OR trim($risk_type) = ''
    OR toLower(coalesce(e.risk_type, '')) CONTAINS toLower($risk_type)
)

AND
(
    $severity IS NULL
    OR trim($severity) = ''
    OR toLower(coalesce(e.severity, '')) = toLower($severity)
)

AND
(
    $country IS NULL
    OR trim($country) = ''
    OR toLower(coalesce(e.country, '')) = toLower($country)
)

AND
(
    $sector IS NULL
    OR trim($sector) = ''
    OR toLower(coalesce(e.sector, '')) CONTAINS toLower($sector)
)

AND (
    $eval_year_gte IS NULL
    OR e.eval_year >= $eval_year_gte
)

AND
(
    $donors IS NULL
    OR size($donors) = 0
    OR ANY(d IN $donors WHERE
        toUpper(d) CONTAINS toUpper(coalesce(e.donor, ''))
        OR toUpper(coalesce(e.donor, '')) CONTAINS toUpper(d)
    )
)

WITH e
ORDER BY
    CASE toLower(trim(coalesce(e.severity, 'low')))
        WHEN 'high' THEN 3
        WHEN 'medium' THEN 2
        ELSE 1
    END DESC,
    coalesce(e.rating, 0) DESC,
    coalesce(e.chunk_index, 0) ASC

LIMIT $limit

OPTIONAL MATCH (e)-[:FROM_CHUNK]->(ch:Chunk)
OPTIONAL MATCH (p:Project {project_id: e.project_id})

RETURN
    e.project_id AS project_id,
    p.title AS title,
    coalesce(e.rating, p.rating) AS rating,

    e.country AS country,
    e.sector AS sector,
    e.donor AS donor,

    e.evidence_id AS evidence_id,

    p.eval_year AS eval_year,

    e.risk_type AS risk_type,
    e.severity AS severity,

    e.chunk_id AS chunk_id,
    coalesce(e.chunk_index, ch.chunk_index) AS chunk_index,

    substring(
        coalesce(e.text, ch.text, ''),
        0,
        500
    ) AS text,

    1.0 AS score
"""


SEARCH_DISTINCT_DONORS_BY_SECTOR = """
MATCH (d:Donor)-[:FUNDS]->(p:Project)-[:BELONGS_TO]->(s:Sector)

WHERE
(
    $sector IS NULL
    OR $sector = ''
    OR toLower(s.name) CONTAINS toLower($sector)
)

RETURN DISTINCT
    d.name AS donor

ORDER BY donor ASC
LIMIT $limit
"""


SEARCH_PROJECT_CHUNKS_BY_DONOR = """
MATCH (d:Donor)-[:FUNDS]->(p:Project)-[:HAS_CHUNK]->(ch:Chunk)

WHERE
(
    $donors IS NULL
    OR size($donors) = 0
    OR toUpper(d.name) IN $donors
)

AND
(
    toLower(ch.text) CONTAINS 'risk'
    OR toLower(ch.text) CONTAINS 'delay'
    OR toLower(ch.text) CONTAINS 'constraint'
    OR toLower(ch.text) CONTAINS 'implementation'
)

RETURN
    ch.chunk_id AS chunk_id,
    ch.text AS text,
    p.project_id AS project_id,
    p.title AS title,
    d.name AS donor,
    p.country AS country,
    p.sector AS sector

LIMIT $limit
"""



DISTINCT_COUNTRIES_QUERY = """
MATCH (c:Country)
RETURN c.name AS value
ORDER BY value
"""

DISTINCT_SECTORS_QUERY = """
MATCH (s:Sector)
RETURN s.name AS value
ORDER BY value
"""

DISTINCT_DONORS_QUERY = """
MATCH (d:Donor)
RETURN d.name AS value
ORDER BY value
"""