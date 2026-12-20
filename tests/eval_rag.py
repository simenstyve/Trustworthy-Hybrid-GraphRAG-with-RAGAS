import asyncio
import os
from langsmith import Client
from langchain_openai import ChatOpenAI
from langsmith.evaluation import evaluate, LangChainStringEvaluator
from dotenv import load_dotenv

# 1. Charger les variables d'environnement
load_dotenv()

client = Client()
dataset_name = "AidData_Risk_Validation_v1"

# --- 2. VÉRIFICATION / CRÉATION DU DATASET (LA PARTIE MANQUANTE) ---
if not client.has_dataset(dataset_name=dataset_name):
    print(f"📦 Dataset '{dataset_name}' non trouvé. Création en cours...")
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Validation des agents GraphRAG Kenya"
    )

    # ICI : Mets tes propres questions métier pour le Kenya
    client.create_examples(
        inputs=[
            {"prompt": "Quels sont les risques majeurs du projet Kitui Sand Dams au Kenya ?"},
            {"prompt": "Liste les projets financés par la Banque Mondiale avec un score de risque > 5."},
            {"prompt": "Y a-t-il des risques de corruption mentionnés pour le secteur de l'eau ?"}
        ],
        outputs=[
            {"answer": "Le risque principal est la gestion des sédiments et le stress hydrique local."},
            {"answer": "Les projets concernés sont SPReD III et Kenya Water Security."},
            {"answer": "Oui, l'analyse mentionne des vulnérabilités dans l'attribution des marchés publics."}
        ],
        dataset_id=dataset.id
    )
    print("✅ Dataset créé avec succès !")

# --- 3. FONCTION DE PRÉDICTION ASYNC ---
async def predict_async(inputs):
    from orchestration.graph_builder import compile_workflow

    # On compile le graphe (Assure-toi que les variables d'env Neo4j/OpenAI sont ok)
    graph = compile_workflow()

    # On utilise AINVOKE pour ton planner async
    response = await graph.ainvoke({
        "query": inputs["prompt"],
        "top_k": 5
    })

    return {"output": response.get("final_report", "Pas de réponse")}

def predict(inputs):
    return asyncio.run(predict_async(inputs))

# --- 4. EXÉCUTION DES TESTS ---
print("🚀 Préparation des évaluateurs...")
evaluators = [
    LangChainStringEvaluator("qa"),
    LangChainStringEvaluator("cot_qa")
]

print(f"🚀 Lancement de l'évaluation sur le dataset : {dataset_name}")

results = evaluate(
    predict,
    data=dataset_name,
    evaluators=evaluators,
    experiment_prefix="GraphRAG-Production-Test",
)

print("✅ Évaluation terminée ! Voir sur : https://smith.langchain.com")