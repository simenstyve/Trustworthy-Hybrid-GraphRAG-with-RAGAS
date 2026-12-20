# scripts/prepare_data.py
# 🎯 SCRIPT COMPLET de préparation des données pour votre architecture cible
# 🤝 Combine le meilleur des deux loaders : conscient des donateurs + prêt pour RAG avec full_text
# from __future__ import annotations
from pathlib import Path
import pandas as pd
from typing import Dict, List
import csv


# =============================================================================
# 🔧 CONFIGURATION - Mappages exacts des colonnes depuis votre notebook + conscience des donateurs
# =============================================================================

RAW_PATH = Path("data/raw/aiddata_ppd_v2.0.csv")
PROCESSED_PATH = Path("data/processed/aiddata_processed_ppd.csv")  # 📁 Votre dossier processed + nom exact

# Colonnes principales (taux de remplissage élevé, toujours chargées)
CORE_COLUMNS: List[str] = [
    "project_id",
    "donor",
    "projectname",               # Titre réel
    "aiddata_longdescription",    # Description (si dispo)
    "aiddata_shortdescription",   # Résumé (si dispo)
    "countryname_WB",            # Pays
    "sector_description",         # Secteur
    "six_overall_rating",         # Note
    "region",
    "evalyear",
    "start_date"
]

# Colonnes spécifiques aux donateurs (chargées si présentes)
DONOR_RATING_COLUMNS: Dict[str, List[str]] = {
    "WB": ["wb_ieg_outcome", "wb_netcommitment"],
    "AfDB": ["afdb_relevance", "afdb_effectiveness", "afdb_efficiency"],
    "GiZ": ["giz_relevance_rating", "giz_effectiveness_rating"],
    "JICA": ["jica_relevance_rating", "jica_effectiveness_rating"],
    "KfW": ["kfw_relevance_rating", "kfw_effectiveness_rating"],
    "IFAD": ["ifad_rating_relevance", "ifad_rating_effectiveness"],
    "GFATM": ["gfatm_LastPerformanceRating"],
    "DFID": ["dfid_relevance", "dfid_effectiveness"],
    "DFAT": ["dfat_relevance", "dfat_effectiveness"],
}

# Métadonnées pour filtrage (PAS embarquées)
METADATA_COLUMNS = [
    "project_id", "donor", "country", "region", "sector",
    "rating", "evalyear", "startyear"
]

class PPD2DataPrep:
    """🚀 Chargeur de données PPD2 production-ready + préprocesseur RAG."""

    def __init__(self, raw_path: Path = RAW_PATH, processed_path: Path = PROCESSED_PATH):
        self.raw_path = raw_path
        self.processed_path = processed_path

    def load_raw(self) -> pd.DataFrame:
        """📥 Charge le CSV, sélectionne dynamiquement les colonnes pertinentes."""
        print(f"📥 Chargement {self.raw_path}")
        df_raw = pd.read_csv(self.raw_path, low_memory=False, dtype=str)

        # Construit la liste complète des colonnes
        all_desired = set(CORE_COLUMNS)
        for cols in DONOR_RATING_COLUMNS.values():
            all_desired.update(cols)

        # Ne garde que les colonnes disponibles
        available = [c for c in all_desired if c in df_raw.columns]
        df = df_raw[available].copy()

        print(f"✅ Chargé {len(df):,} lignes, {len(df.columns)}/{len(all_desired)} colonnes")
        return df


    def canonical_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mappe le schéma source vers un schéma canonique stable pour RAG/Neo4j/FAISS."""

        def first_existing(row_df: pd.DataFrame, candidates: list[str], default: str = ""):
            for col in candidates:
                if col in row_df.columns:
                    return row_df[col]
            return pd.Series([default] * len(row_df), index=row_df.index)

        df = df.copy()

        df["project_title"] = first_existing(
            df, ["project_title", "projectname", "aiddata_title"], ""
        )
        df["country"] = first_existing(
            df, ["country", "countryname_WB", "country_name"], "Unknown"
        )
        df["sector"] = first_existing(
            df, ["sector", "sector_description"], "Unknown"
        )
        df["description"] = first_existing(
            df, ["description", "aiddata_longdescription", "full_description"], ""
        )
        df["summary"] = first_existing(
            df, ["summary", "aiddata_shortdescription", "short_description"], ""
        )
        df["rating"] = first_existing(
            df, ["rating", "six_overall_rating"], ""
        )
        df["evalyear"] = first_existing(
            df, ["evalyear", "evaluation_year"], ""
        )

        if "startyear" not in df.columns:
            if "start_date" in df.columns:
                df["startyear"] = pd.to_datetime(df["start_date"], errors="coerce").dt.year
            else:
                df["startyear"] = pd.NA

        for col in ["project_id", "project_title", "country", "donor", "sector", "description", "summary"]:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("").astype(str).str.strip()

        return df


    def build_full_text(self, df: pd.DataFrame) -> pd.DataFrame:
        # Fusionne le titre, la description et le résumé dans une seule chaîne de texte.
        for col in ['project_title', 'description', 'summary']:
            df[col] = df[col].astype(str).replace(['nan', 'None', 'N/A', ''], '').fillna('')

        # 💡 ASTUCE : Si la description est vide, on utilise le titre
        # pour que le Chunk Neo4j contienne au moins l'intitulé du projet.
        mask = (df['description'].str.len() < 5)
        df.loc[mask, 'description'] = "Description du projet : " + df.loc[mask, 'project_title']

        df['full_text'] = (
            "Titre: " + df['project_title'] + ". " +
            "Description: " + df['description'] + ". " +
            "Résumé: " + df['summary']
        ).str.strip()

        return df


    def validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """🧹 Nettoyage strict pour garantir la synchronisation Neo4j (21 198)."""

        # 1. Nettoyage de l'ID (Enlever .0 et les espaces)
        if 'project_id' in df.columns:
            df['project_id'] = df['project_id'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()

        # 2. Suppression des IDs invalides (vides ou 'nan')
        # Neo4j rejette les MERGE sur des propriétés nulles ou vides.
        invalid_ids = df['project_id'].isin(['nan', 'None', '', 'NULL'])
        if invalid_ids.any():
            print(f"⚠️ IDs invalides détectés : {invalid_ids.sum()} lignes supprimées.")
            df = df[~invalid_ids].copy()

        # 3. Suppression des doublons d'ID (Post-nettoyage)
        before_dedup = len(df)
        df = df.drop_duplicates(subset=['project_id'], keep='first')
        after_dedup = len(df)
        if before_dedup != after_dedup:
            print(f"⚠️ Doublons d'ID supprimés : {before_dedup - after_dedup} lignes.")

        # 4. Supprime les lignes sans contenu textuel réel (RAG Quality)
        text_signal = (
            df["description"].fillna("").str.len() +
            df["summary"].fillna("").str.len()
        )
        has_text = text_signal >= 40
        df = df[has_text].reset_index(drop=True)

        # 5. Conversion des types numériques
        if 'rating' in df.columns:
            df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
        for col in ('evalyear', 'startyear'):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # 6. Trim des colonnes objets
        for col in df.select_dtypes(include=['object']).columns:
            if col != 'full_text':
                df[col] = df[col].str.strip()

        for col in ["country", "donor", "sector"]:
            if col in df.columns:
                df[col] = (
                    df[col]
                    .fillna("Unknown")
                    .astype(str)
                    .str.strip()
                    .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
                )


        print(f"✅ Validation terminée : {len(df):,} projets finaux.")

        return df

    def get_donor_stats(self, df: pd.DataFrame) -> Dict:
        """📊 Rapport rapide de couverture des donateurs."""
        if 'donor' not in df.columns:
            return {}
        return df['donor'].value_counts().to_dict()

    def prepare(self) -> pd.DataFrame:
        """🎯 Pipeline complet: load → map → text → validate."""
        df = self.load_raw()
        df = self.canonical_mapping(df)
        df = self.build_full_text(df)
        df = self.validate_and_clean(df)

        # Stats finales
        print(f"📊 Donateurs: {self.get_donor_stats(df)}")
        print(f"📊 Forme finale: {df.shape}")
        print(f"✅ Prêt pour embedding/indexation: {self.processed_path}")

        return df


    def save(self, df: pd.DataFrame):
        """💾 Sauvegarde avec colonnes ordonnées et Quoting activé."""
        self.processed_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Définir l'ordre souhaité
        # On met l'ID en premier, puis les colonnes "Core", puis le reste
        first_cols = ['project_id', 'project_title', 'country', 'donor', 'rating', 'sector']

        # On récupère toutes les colonnes présentes dans le DF actuel
        all_cols = df.columns.tolist()

        # On construit la liste ordonnée :
        # (Colonnes prioritaires si elles existent) + (Toutes les autres colonnes)
        ordered_cols = [c for c in first_cols if c in all_cols]
        remaining_cols = [c for c in all_cols if c not in ordered_cols]

        final_df = df[ordered_cols + remaining_cols]

        # 2. Sauvegarde robuste
        final_df.to_csv(
            self.processed_path,
            index=False,
            quoting=csv.QUOTE_ALL,  # Indispensable pour éviter le décalage
            encoding='utf-8'
        )
        print(f"💾 Sauvegardé avec colonnes ordonnées : {self.processed_path}")
        print(f"📊 Ordre des colonnes : {', '.join(ordered_cols)} ...")



# =============================================================================
# 🚀 UTILISATION - Lancez partout dans votre projet
# =============================================================================
def main():
    prepper = PPD2DataPrep()
    df_clean = prepper.prepare()
    prepper.save(df_clean)
    print("🎉 Préparation TERMINÉE ! Fichier prêt pour tous les services aval.")

if __name__ == "__main__":
    main()