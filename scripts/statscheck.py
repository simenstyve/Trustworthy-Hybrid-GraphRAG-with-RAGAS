import requests
import sys
from tabulate import tabulate # Une petite librairie pour faire de beaux tableaux
from observability.logger import setup_custom_logger

# Initialisation du logger pour les stats
logger = setup_custom_logger("StatsChecker")

# Configuration de l'URL (Cible l'endpoint que nous avons créé dans main.py)
STATS_URL = "http://localhost:8000/api/v1/admin/stats"

def get_system_statistics():
    """
    Récupère et affiche les statistiques du graphe et du cache.
    """
    try:
        logger.info(f"📊 Connexion à l'API : {STATS_URL}...")
        response = requests.get(STATS_URL, timeout=5)

        if response.status_code == 200:
            data = response.json()

            # Préparation des données pour un affichage élégant
            stats_table = [
                ["Composant", "Valeur / Quantité"],
                ["---", "---"],
                ["Projets dans Neo4j", f"{data.get('total_projects', 0)} dossiers"],
                ["Requêtes en Cache (Redis)", f"{data.get('cached_queries', 0)} entrées"],
                ["Version du Système", data.get("version", "N/A")],
                ["Mode", "Production (Agentic V2)"]
            ]

            print("\n" + "="*40)
            print("📈 RAPPORT D'ÉTAT DU SYSTÈME RAG")
            print("="*40)
            # Affichage simple si tabulate n'est pas installé, sinon affichage beau
            for row in stats_table:
                print(f"{row[0]:<25} : {row[1]}")
            print("="*40 + "\n")

        else:
            logger.error(f"❌ Impossible de récupérer les stats. Code : {response.status_code}")

    except requests.exceptions.ConnectionError:
        logger.critical("🚨 L'API est injoignable. Est-ce que le serveur tourne ?")
    except Exception as e:
        logger.error(f"⚠️ Une erreur est survenue : {e}")

if __name__ == "__main__":
    get_system_statistics()