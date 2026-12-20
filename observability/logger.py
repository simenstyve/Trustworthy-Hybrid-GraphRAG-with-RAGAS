#    Logging (Observabilité) :
#    - En cas de crash à 3h du matin, les logs te permettent de remonter le
#      fil de l'exécution (quel agent a reçu quel input) sans deviner.


# =============================================================================
# 🧐 POURQUOI CETTE STRUCTURE EST "STRONG PRODUCTION READY" ?
# =============================================================================
#
# 1. Scalabilité du Monitoring (Machine-Readable) :
#    - En production, personne ne lit les logs en direct. Ce sont des scripts
#      qui les analysent. Le JSON est le langage universel pour cela,
#      permettant de créer des métriques à partir du texte (ex: taux d'erreurs).
#
# 2. Corrélation des Micro-événements (Observabilité) :
#    - Dans un système agentique, une seule requête utilisateur déclenche
#      10 à 15 lignes de logs réparties sur 5 fichiers différents.
#    - Le champ 'request_id' est la "colle" qui permet de reconstituer
#      l'histoire complète d'une transaction de bout en bout.
#
# 3. Standardisation ISO (Time Precision) :
#    - L'utilisation de 'datetime.utcnow().isoformat()' garantit que tes
#      logs sont synchronisés, peu importe le fuseau horaire du serveur
#      où tourne ton Docker. Crucial pour le debugging post-mortem.
# =============================================================================



import os
import logging
import sys
import json
from datetime import datetime

class JsonFormatter(logging.Formatter):
    """Formate les logs en JSON pour une ingestion facile par les outils de monitoring."""
    def format(self, record):
        log_record = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, 'request_id', 'N/A') # Récupère l'ID si présent
        }
        return json.dumps(log_record)

def setup_custom_logger(name):
    # On vérifie si on est en environnement de production via une variable d'env
    is_prod = os.getenv("ENV") == "production"

    if is_prod:
        formatter = JsonFormatter()
    else:
        # Format plus lisible pour l'œil humain en développement
        formatter = logging.Formatter(
            fmt='%(asctime)s - %(levelname)s - [%(name)s] - %(message)s'
        )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Évite d'ajouter plusieurs handlers si la fonction est appelée 2 fois
    if not logger.handlers:
        logger.addHandler(handler)

    return logger