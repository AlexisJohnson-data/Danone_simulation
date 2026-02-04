# Tableau de Bord Sensoriel-Consommateur

> Une application Streamlit pour l'analyse des données de panels sensoriels et des préférences consommateurs — développée dans le cadre d'une candidature pour le **Stage R&I UX Data Scientist** chez Danone.

## Contexte Métier

En R&I (Recherche & Innovation), comprendre le lien entre les **mesures sensorielles objectives** (évaluations de panels entraînés) et les **préférences consommateurs subjectives** (appréciation globale, intention d'achat) est essentiel pour l'optimisation produit.

Cet outil répond aux défis clés des équipes R&I :
- **Qualité des données** : S'assurer que les données de test sont propres, complètes et correctement structurées
- **Insights consommateurs** : Identifier quels attributs sensoriels influencent la préférence consommateur
- **Optimisation des prototypes** : Comparer les variantes produits et prédire les améliorations
- **Analytique accessible** : Rendre les insights data accessibles via une interface conviviale

## Fonctionnalités

| Fonctionnalité | Description |
|----------------|-------------|
| **Ingestion des données** | Téléchargement de fichiers CSV ou génération de données synthétiques réalistes |
| **Contrôles qualité** | Validation avec messages d'erreur/avertissement clairs |
| **Pipeline de nettoyage** | Imputation des valeurs manquantes, filtrage des outliers, fusion des données |
| **EDA** | Statistiques descriptives, distributions, analyse de corrélation |
| **Comparaison de prototypes** | Comparaison côte à côte des variantes produits (A/B/C) |
| **Analyse des drivers** | Régression Ridge pour identifier les leviers de préférence |
| **Segmentation** | Analyse par segments existants ou clustering K-means |
| **Simulateur What-If** | Prédire l'appréciation pour des combinaisons d'attributs personnalisées |
| **Export** | Téléchargement des données nettoyées et des rapports d'analyse |

## Démarrage Rapide

### Installation

```bash
# Cloner le dépôt
git clone https://github.com/AlexisJohnson-data/Danone_simulation.git
cd Danone_simulation

# Installer les dépendances
pip install -r requirements.txt

# Lancer l'application
streamlit run app.py
```

### Utilisation

1. **Upload & Qualité** — Charger vos données ou générer des données d'exemple, lancer la validation
2. **Aperçu / EDA** — Explorer les distributions et corrélations
3. **Comparaison de prototypes** — Comparer les produits sur l'appréciation et les attributs sensoriels
4. **Drivers (Modèle)** — Entraîner un modèle pour identifier les leviers clés de préférence
5. **Segments** — Analyser par segment consommateur ou découvrir des clusters
6. **Simulateur What-If** — Explorer des scénarios "et si" pour l'optimisation produit
7. **Export** — Télécharger les données nettoyées et les rapports

## Format des Données

### sensory.csv (format long)
| Colonne | Type | Description |
|---------|------|-------------|
| test_id | int/str | ID unique de session d'évaluation |
| product_id | str | Identifiant produit (optionnel) |
| prototype | str | Variante du prototype (A/B/C) |
| attribute | str | Nom de l'attribut sensoriel |
| score | float | Score du panel (échelle 1-9) |

### consumer.csv
| Colonne | Type | Description |
|---------|------|-------------|
| test_id | int/str | Lien vers les données sensorielles |
| consumer_id | str | Identifiant consommateur unique |
| overall_liking | float | Score hédonique (échelle 1-9) |
| purchase_intent | int | 0/1 binaire (optionnel) |
| segment | str | Segment consommateur (optionnel) |

## Alignement avec le Poste R&I UX Data Scientist Danone

Ce projet répond directement aux trois missions principales du stage :

### 1. Gestion de la Base de Données des Tests Consommateurs
- Validation robuste des données avec reporting d'erreurs clair
- Pipeline de nettoyage gérant les valeurs manquantes et outliers
- Fusion structurée des données (sensoriel ↔ consommateur)

### 2. Amélioration UX/UI des Outils Data
- Interface Streamlit intuitive avec navigation par sidebar
- Retour visuel clair (états succès/avertissement/erreur)
- Widgets interactifs pour l'exploration (sliders, filtres)
- Visualisation de données professionnelle

  <img width="1343" height="774" alt="image" src="https://github.com/user-attachments/assets/2846dd63-44f0-4ae5-a901-c29eeb5a7ea4" />


### 3. Liaison des Données Sensorielles et Consommateurs
- Analyse de corrélation entre attributs et appréciation
- Modèles de régression pour l'identification des drivers
- Comparaison de prototypes avec insights actionnables
- Simulateur what-if pour l'optimisation produit

  <img width="1413" height="762" alt="image" src="https://github.com/user-attachments/assets/55016177-b6d6-411c-82af-819b2f04b9e9" />


## Choix Techniques

| Choix | Justification |
|-------|---------------|
| **Streamlit** | Prototypage rapide, faible barrière à l'entrée|
| **Pandas** | Standard pour la manipulation de données, familier aux data scientists |
| **scikit-learn** | Modèles simples et interprétables (Ridge, Random Forest) |
| **Matplotlib** | Visualisation fiable, pas de dépendances lourdes |
| **Structure modulaire** | Séparation des responsabilités, composants testables |

### Pourquoi la Régression Ridge pour les Drivers ?
- **Coefficients interprétables** : Mesure directe de l'impact des attributs
- **Gère la multicolinéarité** : Les attributs sensoriels sont souvent corrélés
- **Features standardisées** : Les coefficients sont comparables entre attributs
- **Pas de boîte noire** : Les résultats peuvent être expliqués aux parties prenantes

## Structure du Projet

```
Danone_simulation/
├── app.py                 # Application Streamlit principale
├── requirements.txt       # Dépendances Python
├── README.md              # Ce fichier
└── src/
    ├── __init__.py
    ├── data_generation.py # Générateur de données synthétiques
    ├── validation.py      # Contrôles qualité des données
    ├── preprocessing.py   # Nettoyage et fusion
    ├── analysis.py        # Modèles statistiques
    ├── viz.py             # Fonctions de visualisation
    └── report.py          # Génération de rapports
```

## Limitations & Prochaines Étapes

### Limitations Actuelles
- **Pas de stockage persistant** : Les données sont stockées en session state uniquement
- **Imputation simple** : Basée sur la médiane, pourrait utiliser des méthodes plus sophistiquées
- **Tests statistiques limités** : Pas de tests de significativité pour les comparaisons de prototypes
- **Mono-utilisateur** : Pas de fonctionnalités multi-utilisateurs ou collaboratives

### Améliorations Potentielles (Périmètre du Stage)
1. **Intégration base de données** : Connexion à SQL/BigQuery pour le stockage persistant
2. **Tests statistiques** : Ajout d'ANOVA/t-tests pour les comparaisons de prototypes
3. **Rapports interactifs** : Intégration Power BI pour les tableaux de bord stakeholders
4. **Traitement par lots** : Gérer plusieurs tests simultanément
5. **Authentification utilisateur** : Accès basé sur les rôles pour différentes équipes
6. **Monitoring qualité automatisé** : Alertes pour les problèmes de qualité des données

### Hypothèses Retenues
- **Échelle 9 points** : Échelle hédonique standard supposée (1-9)
- **Format long sensoriel** : Une ligne par (test_id, attribut)
- **Données consommateurs agrégées** : Moyennées par test pour l'analyse des drivers
- **Relations linéaires** : Ridge suppose des relations linéaires attribut-appréciation

## Auteur

Développé dans le cadre d'une candidature pour le **Stage R&I UX Data Scientist (Mars-Avril 2026)** chez Danone Research & Innovation, Gif-sur-Yvette.

---

*Ce projet démontre des compétences en gestion de la qualité des données, analytics consommateur et développement d'outils data orientés UX — les compétences clés requises pour le poste.*
