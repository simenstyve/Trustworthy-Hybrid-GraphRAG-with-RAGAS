# =============================================================================
# 🧐 POURQUOI CETTE APPROCHE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Détection de la "Zombie App" :
#    - Parfois, le processus Python tourne, mais la connexion Redis est morte.
#      En interrogeant l'endpoint /health (qui teste les drivers), tu évites
#      que ton serveur reste en ligne alors qu'il est incapable de répondre.
#
# 2. Résilience au Démarrage (Start Period) :
#    - Le script gère les tentatives (retries). C'est crucial car Neo4j met
#      souvent 10-15 secondes de plus que l'API pour être prêt au boot.
#
# 3. Automation Ops :
#    - En renvoyant un code de sortie (sys.exit(0) ou 1), tu parles le langage
#      natif des orchestrateurs (Docker, K8s, AWS ECS). Ils peuvent ainsi
#      isoler le conteneur défaillant du reste du trafic automatiquement.
# =============================================================================

import sys
import requests
import time
from observability.logger import setup_custom_logger

# Initialisation d'un logger dédié au monitoring
logger = setup_custom_logger("HealthCheck")

# Configuration (à adapter selon ton environnement)
API_URL = "http://localhost:8000/api/v1/admin/health"
MAX_RETRIES = 3

def check_system_health():
    """
    Vérifie l'état de santé global via l'endpoint dédié de FastAPI.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # On interroge l'API Gateway
            response = requests.get(API_URL, timeout=5)

            if response.status_code == 200:
                health_data = response.json()

                # Vérification logique des sous-services
                services = health_data.get("services", {})
                is_degraded = any(status != "up" for status in services.values())

                if is_degraded:
                    logger.warning(f"⚠️ Système dégradé : {services}")
                    # On peut décider de renvoyer 0 (Ok) ou 1 (Erreur) selon la politique
                    sys.exit(1)

                logger.info("✅ Système opérationnel et tous les services sont UP.")
                sys.exit(0) # Succès
            else:
                logger.error(f"❌ API répond avec le code {response.status_code}")

        except requests.exceptions.RequestException as e:
            logger.warning(f"Attempt {attempt}/{MAX_RETRIES} : API injoignable ({e})")
            time.sleep(2)

    logger.critical("🚨 ÉCHEC CRITIQUE : Le système ne répond plus.")
    sys.exit(1) # Échec pour Docker/K8s

if __name__ == "__main__":
    check_system_health()