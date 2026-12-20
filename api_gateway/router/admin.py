# Endpoints Health & Stats (GET)

# =============================================================================
# 🧐 POURQUOI CETTE STRUCTURE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Observabilité (Monitoring) :
#    - L'endpoint /health est la cible parfaite pour un outil comme UptimeRobot
#      ou Kubernetes Probes. Si Neo4j tombe, le système le signale avant que
#      les utilisateurs ne s'en aperçoivent.
#
# 2. Diagnostic Rapide (No Black Box) :
#    - En cas de comportement étrange, /stats permet de vérifier instantanément
#      si les données sont bien présentes dans le graphe ou si le cache se
#      remplit correctement.
#
# 3. Isolation Admin/User :
#    - En séparant ces routes dans admin.py, tu peux facilement leur appliquer
#      une couche de sécurité supplémentaire (ex: restriction par IP ou
#      clé API administrateur) dans le futur.
# =============================================================================

from fastapi import APIRouter, Depends, HTTPException
from api_gateway.dependencies import get_redis, get_neo4j
import time

router = APIRouter()

@router.get("/health", tags=["Admin"])
async def health_check(
    r = Depends(get_redis),
    driver = Depends(get_neo4j)
):
    """
    Vérifie l'état de santé de tous les composants critiques du RAG.
    """
    health_status = {
        "status": "healthy",
        "timestamp": time.time(),
        "services": {}
    }

    # 1. Test Redis
    try:
        r.ping()
        health_status["services"]["redis"] = "up"
    except Exception as e:
        health_status["services"]["redis"] = f"down: {str(e)}"
        health_status["status"] = "degraded"

    # 2. Test Neo4j
    try:
        driver.verify_connectivity()
        health_status["services"]["neo4j"] = "up"
    except Exception as e:
        health_status["services"]["neo4j"] = f"down: {str(e)}"
        health_status["status"] = "degraded"

    return health_status

@router.get("/stats", tags=["Admin"])
async def get_rag_stats(
    r = Depends(get_redis),
    driver = Depends(get_neo4j)
):
    """
    Récupère des statistiques sur le contenu du graphe et du cache.
    """
    try:
        # Stats Neo4j via une session de lecture
        with driver.session() as session:
            result = session.run("MATCH (p:Project) RETURN count(p) as count")
            project_count = result.single()["count"]

        # Stats Redis (nombre de clés dans le cache)
        cache_count = len(r.keys("cache:*"))

        return {
            "total_projects_in_graph": project_count,
            "total_cached_queries": cache_count,
            "system_mode": "production_agentic_v2"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la récupération des stats: {str(e)}")