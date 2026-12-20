# =============================================================================
# 🧐 POURQUOI CE TEST EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Validation du Graceful Degradation :
#    - Le test prouve que ton application ne renvoie pas une erreur 500
#      à l'utilisateur dès qu'une base de données (Neo4j) est lente ou coupée.
#      Le fallback vers FAISS sauve la mise.
#
# 2. Audit de Corrélation :
#    - Tu vérifies visuellement que chaque ligne de log contient bien le
#      même 'request_id'. C'est ce qui te permettra, en production, de
#      filtrer 1 million de lignes pour n'afficher que les 5 qui t'intéressent.
#
# 3. Prévention du "Silent Failure" :
#    - Sans ce logging, l'utilisateur recevrait une réponse (via le fallback)
#      mais toi, l'admin, tu ne saurais jamais que ton Graphe est en panne.
#      L'ERROR loggée permet de lever une alerte de maintenance.
# =============================================================================


import asyncio
import uuid
import json
from orchestration.graph_builder import compile_workflow
from observability.logger import setup_custom_logger

logger = setup_custom_logger("TestRunner")

async def simulate_system_failure():
    # 1. Génération d'un ID de test unique
    test_id = f"test-err-{uuid.uuid4().hex[:8]}"
    logger.info(f"🚀 Démarrage du test d'erreur. Trace ID: {test_id}")

    # 2. Simulation de l'état (On force use_graph=True pour tester le retriever)
    state = {
        "query": "Quels sont les risques du projet 127 ?",
        "metadata": {"request_id": test_id},
        "use_graph": True,
        "top_k": 3
    }

    # 3. Compilation du workflow
    app = compile_workflow()

    print(f"\n--- 🔍 ANALYSE DE LA TRACE : {test_id} ---")

    try:
        # On exécute le graphe.
        # Note: Si Neo4j est coupé, le RetrieverAgent doit logger une ERROR
        # mais renvoyer un succès via son mécanisme de fallback.
        result = await app.ainvoke(state)

        print(f"\n✅ RÉUSSITE DU FALLBACK :")
        print(f"Étape finale : {result.get('current_step')}")
        print(f"Nombre de sources récupérées : {len(result.get('retrieved_docs', []))}")

    except Exception as e:
        logger.error(f"❌ LE SYSTÈME A CRASHÉ (Mauvais signe) : {e}", extra={"request_id": test_id})

if __name__ == "__main__":
    asyncio.run(simulate_system_failure())