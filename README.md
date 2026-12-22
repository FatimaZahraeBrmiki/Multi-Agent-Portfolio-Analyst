# Multi-Agent Portfolio Analyst — LangGraph

Système multi-agents d'analyse de portefeuille boursier construit avec **LangGraph**,
**Google Gemini** (offre gratuite) et **Tavily** (recherche web optionnelle), avec une
interface **Streamlit** et un lanceur en ligne de commande.

> **Avertissement** — Ce projet est un outil pédagogique et informatif. Il ne constitue
> pas un conseil en investissement, une recommandation personnalisée ni une sollicitation
> financière. Les rapports produits distinguent les faits calculés, les éléments issus de
> la recherche web, les limites et les pistes de réflexion, et rappellent qu'aucune
> décision ne doit être prise sans vérification ni accompagnement professionnel.

---

## 1. Fonctionnalités

- **Quatre agents spécialisés** coordonnés par un **Team Supervisor** :
  - **Read Portfolio Agent** : lecture sécurisée, validation ligne par ligne et calculs
    déterministes sur le portefeuille (poids, HHI, ancienneté moyenne, anomalies).
  - **Search Agent** : plan de recherche Tavily (marché, symboles, secteurs), collecte
    des sources, synthèse citée par LLM avec registre de sources `S1…Sn`.
  - **Document Writer Agent** : rédaction structurée en 7 sections, validation des
    citations et des recommandations, export **Markdown** et **PDF**.
  - **Team Supervisor** : choisit chaque action suivante via les arêtes conditionnelles
    d'un vrai `StateGraph` LangGraph ; les agents ne s'appellent jamais directement et
    échangent uniquement via l'état partagé.
- **Nœud déterministe `compute_analysis`** : consolide les constats (`F1…Fn`), les
  limites et les indicateurs indisponibles sans aucun appel LLM.
- **Deux modes d'exécution** :
  - *complet* : portefeuille + recherche web Tavily (si la clé est absente, la recherche
    échoue proprement et le rapport poursuit en mode dégradé) ;
  - *portefeuille seul* : aucune requête web, aucune source externe.
- **Rapports en français ou en anglais** (corps du rapport dans la langue choisie,
  titres de sections exacts en anglais), exportés dans `reports/` en `.md` et `.pdf`.
- **Interface Streamlit** repensée (thème FinTech clair chaleureux, CSS centralisé
  dans `ui/theme.py`, icônes Lucide embarquées, aucun emoji décoratif) : fond principal
  `#FAF8F5`, barre latérale et cartes blanches `#FFFFFF` (sidebar fixe ≈ 17 % de la
  largeur desktop, bloc connexions/réglages ancré en bas), texte principal `#242424`,
  texte secondaire `#85817C`, corail primaire `#F26A3D`, ambre secondaire `#E9A23B`,
  accent action `#CC4A1F` réservé aux actions principales, vert `#239B72` / rouge
  `#D95757` uniquement pour les statuts réels, bordures `#ECE4DA` ; titres de page
  32 px, titres de section 20 px, valeurs KPI 30 px, badges arrondis pour les secteurs
  et statuts :
  - barre latérale de marque **Portfolio Analyst** avec navigation
    `Overview` / `Portfolio` / `Analysis` / `Reports` / `Settings`, état des connexions
    Gemini/Tavily, modèle LLM actif et accès direct aux réglages ;
  - **Overview** (`Portfolio Overview`) : bouton **Run Analysis**, cartes KPI
    (`Total Invested`, `Number of Assets`, `Number of Sectors`, `Portfolio Allocation`),
    graphiques Plotly (allocation par secteur horizontale, répartition des actifs en
    anneau avec légende, composition sectorielle → symbole en treemap), section
    **Portfolio Concentration** (positions principales et indicateurs HHI) et section
    **Recent Analysis** (dernière exécution réelle de la session ou état vide explicite) —
    uniquement à partir de l'aperçu déterministe ;
  - **Portfolio** : boutons **Import Portfolio**, **Upload JSON** et **Add Asset**
    (désactivé, expliqué), exemple intégré téléchargeable ou import JSON, aperçu de
    validation sans LLM, tableaux secteur/positions (`Symbol`, `Sector`, `Quantity`,
    `Purchase Price`, `Total Invested`, `Purchase Date`, `Status`), zone de validation et
    hypothèses de calcul ; la suppression d'un fichier importé demande confirmation ;
  - **Analysis** : préconditions explicites, diagramme du graphe et statuts réels des
    quatre agents dérivés de l'état/trace LangGraph (aucun statut simulé), bouton
    **Run Analysis**, état de chargement puis **journal d'exécution en direct**
    (streaming), résultats en 6 KPI et 4 onglets (`Analysis findings`, `Web research`,
    `Supervision & trace`, `Data quality`), section **Run History** (10 dernières
    tentatives réelles de la session, succès comme échecs) ; **Clear result** demande
    confirmation ;
  - **Reports** : bibliothèque des rapports présents dans `reports/` et du dernier rapport
    de session, cartes avec date UTC, langue, statut et aperçu du contenu, aperçu
    Markdown, téléchargements **Download PDF** (principal) puis **Download Markdown**
    (désactivés si le fichier manque), statuts de validation/export ;
  - **Settings** : sections **AI Configuration** (cartes **Gemini API** et **Tavily API**
    avec indicateurs `Connected` / `Disconnected`, variables d'environnement, sans valeur
    secrète), **Model Configuration** (modèle actif et paramètres en lecture seule),
    **Report Preferences** (langue `Français (FR)` / `English (EN)`, recherche web,
    dossier des rapports), **Workflow Settings** (curseur `Maximum Supervisor steps` de 5
    à 30, consigne utilisateur, **Reload configuration** et **Reset preferences** avec
    confirmation) ; les préférences de session persistent entre les pages.
- **Aucune métrique inventée** : valeur actuelle, plus-value et rendement ne sont jamais
  affichés lorsqu'ils sont indisponibles ; les états vides et erreurs d'import sont
  explicites (fichier invalide, clé manquante, portefeuille absent).
- **CLI** : `scripts/run_workflow.py` pour exécuter le même workflow dans un terminal.
- **Fiabilité** : aucune donnée de prix inventée, aucune valeur actuelle ni performance
  extrapolée sans cours vérifié ; anomalies et données manquantes explicitement
  signalées ; Supervisor à liste fermée d'actions avec repli déterministe.
- **LLM : Google Gemini uniquement** (`langchain-google-genai`). Aucun modèle local
  (Ollama) ni OpenAI n'est utilisé.

---

## 2. Architecture multi-agents

```mermaid
flowchart TD
    START([START]) --> SUP[Team Supervisor]
    SUP -->|read_portfolio| RP[Read Portfolio Agent]
    SUP -->|search_agent| SA[Search Agent]
    SUP -->|compute_analysis| CA[Nœud déterministe compute_analysis]
    SUP -->|write_report| DW[Document Writer Agent]
    SUP -->|finalize| FIN[Finalisation]
    RP --> SUP
    SA --> SUP
    CA --> SUP
    DW --> SUP
    FIN --> END([END])
```

Le Supervisor est le seul à décider de l'action suivante. `route_from_supervisor` lit
`current_action` dans l'état et aiguille le graphe ; chaque worker retourne ensuite au
Supervisor. Les agents ne communiquent qu'en déposant leurs artefacts Pydantic
(`PortfolioReport`, `SearchReport`, `AnalysisReport`, `ReportArtifact`) dans l'état
partagé `PortfolioGraphState`.

### Composants

| Composant | Fichier | Rôle |
|---|---|---|
| Team Supervisor | `agents/supervisor.py` | Actions légales, arbitrages LLM si plusieurs options, sinon routage direct |
| Read Portfolio Agent | `agents/read_portfolio_agent.py` + `services/portfolio_service.py` | Validation JSON, positions, poids, HHI, ancienneté, anomalies |
| Search Agent | `agents/search_agent.py` | Plan de requêtes Tavily, collecte, synthèse citée `S#`, réparation des citations |
| Document Writer Agent | `agents/doc_writer_agent.py` | Rédaction LLM structurée, assemblage des 7 sections, validation, export MD/PDF |
| `compute_analysis` | `services/analysis_service.py` | Constats `F#`, limite de marché, métriques indisponibles |
| Graphe & état | `graph/state.py`, `graph/nodes.py`, `graph/workflow.py` | `StateGraph`, nœuds, routage conditionnel, streaming, construction du workflow |

### Politique de routage du Supervisor

Le Supervisor calcule d'abord la liste fermée des **actions légales** à partir d'un
résumé compact de l'état (`SupervisorBrief`). Le LLM n'est consulté **que lorsqu'il
existe un véritable arbitrage** (plusieurs actions légales) afin d'économiser le quota
gratuit Gemini ; sinon l'action unique est routée directement avec une raison
déterministe.

| Situation | Actions légales | Décision |
|---|---|---|
| Portefeuille pas encore lu | `read_portfolio` | Forcée |
| Portefeuille illisible, vide ou sans ligne valide | `finalize` | Forcée (échec) |
| Portefeuille exploitable, recherche activée, pas encore lancée | `search_agent` | Forcée |
| Recherche en échec transitoire avec relance disponible | `search_agent`, `compute_analysis` | **Arbitrage LLM** (repli : `compute_analysis`) |
| Recherche terminée, non relançable, désactivée ou sans clé Tavily | `compute_analysis` | Forcée |
| Analyse consolidée en échec | `finalize` | Forcée |
| Analyse prête, rapport pas encore tenté | `write_report` | Forcée |
| Rapport valide | `finalize` | Forcée |
| Rapport invalide avec réparation disponible | `write_report`, `finalize` | **Arbitrage LLM** (repli : `write_report`) |
| Rapport invalide, budget de réparation épuisé | `finalize` | Forcée |
| Budget `max_steps` atteint | `finalize` | Forcée |

- Budgets par défaut : `max_steps=12`, `max_search_retries=1`, `max_writer_retries=1`.
- En cas de réponse LLM invalide, le Supervisor effectue **une tentative de réparation**
  du JSON, puis bascule sur un **repli déterministe**.
- Le LLM peut enrichir `instructions` (par exemple cibler les erreurs de validation ou
  simplifier une relance de recherche) ; ces consignes sont transmises aux nœuds
  concernés (`search_agent`, `write_report`).
- Les champs `trace`, `errors` et `supervisor_history` sont cumulatifs
  (`operator.add`). `errors` est un journal d'incidents : une erreur transitoire résolue
  par une relance reste visible dans le journal même si le statut final est `completed`.

### Statuts du workflow

| Statut | Condition |
|---|---|
| `completed` | Portefeuille complet, recherche non dégradée (ou désactivée), rapport validé et export complet |
| `partial` | Rapport produit mais portefeuille partiellement valide, recherche en échec/partielle/vide, ou export PDF incomplet |
| `failed` | Portefeuille inutilisable, analyse absente/en échec, rapport non validé ou budget épuisé avant production du rapport |

---

## 3. Portefeuille d'entrée

Le fichier d'entrée doit être un **tableau JSON** (UTF-8, BOM accepté, taille maximale
2 Mo) d'objets contenant exactement les champs suivants :

```json
[
  {
    "symbol": "AAPL",
    "sector": "Technology",
    "quantity": 13,
    "purchase_price": 1202.57,
    "total_invested": 15633.41,
    "purchase_date": "2022-03-12"
  }
]
```

| Champ | Type | Règle |
|---|---|---|
| `symbol` | chaîne | Non vide, 20 caractères max, normalisé en majuscules (`A-Z`, `0-9`, `.`, `-`, `^`) |
| `sector` | chaîne | Non vide, 80 caractères max |
| `quantity` | nombre | Strictement positif, fini |
| `purchase_price` | nombre | Strictement positif, fini |
| `total_invested` | nombre | Strictement positif, fini ; utilisé comme **coût d'acquisition déclaré** |
| `purchase_date` | date | Format `AAAA-MM-JJ`, sans heure |

Un exemple complet de 8 positions est fourni dans `data/sample_portfolio.json`. Il est
également téléchargeable depuis l'interface.

### Règles de validation et de calcul

- Les lignes invalides sont **exclues** et signalées (numéro de ligne, champ, message) ;
  le portefeuille passe en statut `partial` s'il reste au moins une ligne valide, sinon
  `failed`.
- Une date d'achat postérieure à la date d'analyse est une erreur (ligne exclue).
- Une incohérence entre `total_invested` et `quantity * purchase_price` est signalée
  lorsque l'écart dépasse `max(1,0 ; 1 % du total déclaré)` ; le montant déclaré
  `total_invested` reste la base de calcul.
- Les doublons et incohérences de secteur pour un même symbole sont signalés.
- **Indicateurs calculés** sur le coût d'acquisition : montant total, poids par position
  (symboles agrégés) et par secteur, HHI sectoriel et par position, nombre de positions
  et de secteurs, top 1 / top 3, ancienneté moyenne pondérée par le coût, complétude des
  données.
- **Indicateurs explicitement indisponibles** : valeur actuelle, plus-value latente,
  rendement, volatilité, bêta, VaR, ratio de Sharpe, exposition devise/géographique. Ils
  ne sont jamais inventés et aucun cours n'est extrait des extraits de recherche web.
- L'unité monétaire n'étant pas fournie par le schéma d'entrée, les montants sont
  présentés sans devise.

---

## 4. Rapport produit

Le rapport contient toujours les **7 sections exactes** suivantes (titres en anglais) :

1. `1. Introduction on Market Landscape`
2. `2. Portfolio Overview`
3. `3. Investment Strategy`
4. `4. Performance Analysis`
5. `5. Recommendations`
6. `6. Conclusion`
7. `7. References`

- **Langue** : le corps est rédigé en français (`fr`, défaut) ou en anglais (`en`) ;
  les titres restent ceux ci-dessus. Le prompt impose la langue dans le message système
  et dans le message utilisateur ; la validation rejette en outre tout brouillon
  majoritairement rédigé dans l'autre langue (globalement ou dans une section narrative)
  et déclenche une réparation.
- **Faits, estimations et recommandations** : les constats internes sont référencés
  `F1…Fn`, les sources web `S1…Sn`. Les recommandations doivent citer des preuves
  (`F#` / `S#`) et comporter une observation, une justification et des limites.
- **Rédaction structurée** : le LLM produit un objet `ReportDraft` (6 blocs narratifs +
  liste de recommandations) ; le code assemble les titres, la section 7 et les références.
  La section `7. References` n'inclut que les sources externes réellement citées dans le
  texte, plus les sources internes (portefeuille, calculs).
- **Validation** : structure des 7 sections, langue de rédaction, citations `[S#]` / `[F#]`
  existantes et bien formées (les plages comme `[S1-S3]` ou le texte libre entre crochets
  sont refusés), références de recommandations valides, présence des mises en garde. Un
  rapport invalide peut être réparé (une tentative par défaut) avec les erreurs transmises
  au rédacteur.
- **Export** : Markdown et PDF (`report_AAAAMMJJ_HHMMSS_<8 hex>.md/.pdf`) dans
  `reports/` (ou `REPORT_OUTPUT_DIR`). Le PDF est généré avec ReportLab à partir d'un
  sous-ensemble Markdown (titres, paragraphes, listes, tableaux, citations, blocs de
  code) ; les caractères Unicode non compatibles Helvetica/WinAnsi sont remplacés de
  façon contrôlée. Si le PDF échoue, le Markdown est conservé et l'export est marqué
  `partial`.

---

## 5. Installation

Prérequis : **Python 3.12** (testé avec 3.12.10 ; 3.11+ recommandé) et un accès réseau
pour les appels Gemini/Tavily.

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
# Windows PowerShell / CMD :
.venv\Scripts\activate
# Git Bash / Linux / macOS :
# source .venv/Scripts/activate

# 2. Installer les dépendances épinglées
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Créer le fichier de configuration local
# Windows :
copy .env.example .env
# Git Bash / Linux / macOS :
# cp .env.example .env
```

### Clés API (offres gratuites)

| Variable | Obligatoire | Où l'obtenir |
|---|---|---|
| `GEMINI_API_KEY` | Oui (pour exécuter le workflow) | <https://aistudio.google.com/apikey> |
| `GOOGLE_API_KEY` | Non | Alias de repli, utilisé seulement si `GEMINI_API_KEY` est vide |
| `TAVILY_API_KEY` | Non (requis pour le mode complet avec recherche) | <https://app.tavily.com/home> |

Sans clé Gemini, l'interface affiche un avertissement et désactive le bouton de lancement ;
la CLI s'arrête avec un message explicite. Sans clé Tavily, le mode « recherche activée »
échoue proprement sans appel réseau : le Search Agent passe en `failed` non renouvelable et
le rapport est produit en mode dégradé avec la mention explicite de l'absence de contexte
de marché.

### Variables de configuration (`.env`)

| Variable | Défaut | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | Clé Google AI Studio (prioritaire) |
| `GOOGLE_API_KEY` | — | Alias de repli si `GEMINI_API_KEY` est vide |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Modèle Gemini (offre gratuite). `gemini-2.5-flash` renvoie `404 NOT_FOUND` pour les nouveaux comptes ; `gemini-3.5-flash-lite` est aussi disponible mais a montré des `503 UNAVAILABLE` intermittents |
| `LLM_TEMPERATURE` | `0.0` | Température (0 à 2) |
| `LLM_MAX_OUTPUT_TOKENS` | `8192` | Tokens de sortie max (256 à 65536) |
| `LLM_TIMEOUT_SECONDS` | `90` | Timeout des appels LLM |
| `LLM_MAX_RETRIES` | `2` | Tentatives internes du client LLM (0 à 5) |
| `TAVILY_API_KEY` | — | Clé Tavily (optionnelle) |
| `TAVILY_MAX_RESULTS` | `4` | Résultats par requête (1 à 10) |
| `TAVILY_SEARCH_DEPTH` | `basic` | `basic` ou `advanced` |
| `SEARCH_MAX_QUERIES` | `8` | Nombre maximal de requêtes du plan de recherche (1 à 20) |
| `REPORT_LANGUAGE` | `fr` | Langue du corps du rapport (`fr` ou `en`) |
| `REPORT_OUTPUT_DIR` | `reports` | Dossier de sortie des rapports (relatif à la racine du projet) |
| `MAX_SUPERVISOR_STEPS` | `12` | Budget d'étapes du Supervisor (5 à 30) |

Les variables d'environnement système priment sur `.env`. Le fichier `.env` n'est pas
versionné (`.gitignore`).

### Vérifier l'installation

```bash
.venv/Scripts/python.exe scripts/check_setup.py
```

Le script vérifie la configuration (présence de `.env` et des clés) et, si les clés sont
renseignées, effectue un appel réel minimal à Gemini et à Tavily. Sans clé, les
intégrations sont marquées `[IGNORÉ]` et le code de sortie reste `0`. Une intégration
configurée mais en échec renvoie le code `1`.

---

## 6. Utilisation

### Interface Streamlit (recommandée)

```bash
.venv/Scripts/python.exe -m streamlit run app.py
```

L'application s'ouvre sur <http://localhost:8501> (interface en anglais, design FinTech
clair, police Inter avec repli système) :

1. **Barre latérale** : marque **Portfolio Analyst**, sous-titre
   `AI-Powered Portfolio Intelligence`, navigation à 5 pages (`Overview`, `Portfolio`,
   `Analysis`, `Reports`, `Settings`), bloc **Connections** avec état Gemini/Tavily
   (`Connected` / `Disconnected` — les valeurs des clés ne sont jamais affichées), modèle
   LLM actif, préférences de session (langue, recherche web, étapes), bouton **Settings**
   et note de périmètre.
2. **Overview** (`Portfolio Overview`) : bouton **Run Analysis**, cartes KPI et trois
   graphiques Plotly calculés depuis l'aperçu déterministe du portefeuille actif (exemple
   intégré ou fichier importé), section **Portfolio Concentration** et section
   **Recent Analysis** (issue de la dernière exécution réelle, ou état vide) ; la valeur
   actuelle et les rendements ne sont jamais affichés car absents du schéma.
3. **Portfolio** : actions **Import Portfolio**, **Upload JSON** et **Add Asset**
   (désactivé : la saisie manuelle n'est pas prise en charge, seul l'import JSON est
   validé), choix de l'exemple intégré (téléchargeable en JSON) ou import d'un fichier
   JSON. L'aperçu de validation est calculé localement sans appel LLM ; le tableau des
   positions expose `Symbol`, `Sector`, `Quantity`, `Purchase Price`, `Total Invested`,
   `Purchase Date` et `Status` (`Valid` / `Valid · Warning`). Le fichier importé est
   stocké en session, écrit dans un dossier temporaire dédié sous un nom assaini lors de
   l'exécution, puis supprimé à la fin ; le rapport n'affiche que ce nom de fichier,
   jamais le chemin temporaire. La suppression du fichier demande confirmation.
4. **Analysis** :
   - avant exécution, préconditions explicites (clé Gemini, fichier importé, clé Tavily)
     et statuts réels `Not started` / `Disabled` / `Not configured` ;
   - le bouton **Run Analysis** lance le graphe LangGraph ; un état de chargement puis le
     panneau `st.status` déroulent le **journal d'exécution en direct** (décisions du
     Supervisor, lecture, recherche, analyse, rédaction, finalisation) ; **Clear result**
     efface le dernier résultat de session après confirmation ;
   - après exécution : diagramme du flux avec statuts réels, timeline des quatre agents
     (rôle, statut, résultat, métadonnées), 6 KPI de résultat et 4 onglets :
     **Analysis findings** (constats `F#`, métriques indisponibles, méthodologie),
     **Web research** (plan, affirmations citées, registre des sources, échecs),
     **Supervision & trace** (décisions du Supervisor et journal complet), **Data
     quality** (validation, anomalies, limites) ; **View report** ouvre le rapport dans
     **Reports** ;
   - la section **Run History** liste les dix dernières tentatives réelles de la session
     (date UTC, source, langue, mode, statut, étapes, durée, référence de rapport), y
     compris les échecs de configuration ou d'exécution.
5. **Reports** : bibliothèque locale (`reports/` + dernier artefact de session), triée du
   plus récent au plus ancien, avec cartes affichant date UTC, langue, statut réel,
   portefeuille source et aperçu du contenu ; titre, nombre de sources citées, aperçu
   Markdown et téléchargements **Download PDF** puis **Download Markdown**. Les rapports
   sans statut de session sont marqués `File available` / `PDF only`. Si un fichier
   manque, le bouton correspondant est désactivé (`PDF unavailable` / `Markdown unavailable`).
6. **Settings** : sections **AI Configuration** (cartes **Gemini API** et **Tavily API** :
   statut `Connected` / `Disconnected`, variables d'environnement, sans valeur secrète),
   **Model Configuration** (modèle actif, fournisseur, température, jetons, timeout,
   tentatives — lecture seule), **Report Preferences** (langue `Français (FR)` /
   `English (EN)`, activation de la recherche web, dossier des rapports) et **Workflow
   Settings** (curseur `Maximum Supervisor steps` de 5 à 30, consigne utilisateur,
   valeurs par défaut de l'environnement, bouton **Reload configuration** qui recharge
   `.env` sans perdre les préférences de session et bouton **Reset preferences** avec
   confirmation).

### Ligne de commande

```bash
# Portefeuille d'exemple, recherche web activée (clés requises dans .env)
.venv/Scripts/python.exe scripts/run_workflow.py

# Mode portefeuille seul, rapport en anglais, budget de 8 étapes
.venv/Scripts/python.exe scripts/run_workflow.py --no-search --language en --max-steps 8

# Portefeuille personnalisé et consigne utilisateur
.venv/Scripts/python.exe scripts/run_workflow.py \
  --portfolio data/sample_portfolio.json \
  --output-dir reports \
  --request "Mettre l'accent sur la concentration sectorielle."
```

La CLI imprime la trace du graphe au fil de l'eau, le statut final, le résumé, les
chemins des rapports exportés et les incidents journalisés. Codes de sortie : `0` si un
rapport a été produit (`completed` ou `partial`), `1` en cas d'échec d'exécution, `2`
pour une erreur de configuration ou d'arguments.

### Tests

```bash
.venv/Scripts/python.exe -m pytest -q
```

Les tests sont **entièrement hors ligne** : ils utilisent un faux LLM, un faux outil
Tavily, une horloge fixe et des dossiers temporaires. Aucune clé n'est nécessaire.
La suite couvre le domaine (config, portefeuille, recherche, rédaction, Supervisor,
graphe, imports, CLI) ainsi que l'interface : tests `AppTest` des cinq pages et des
parcours (exécution factice complète, mode portefeuille seul, clé Tavily absente, import
assaini, erreurs, streaming) et tests unitaires du thème/composants, des icônes, des
statuts dérivés et de la bibliothèque de rapports.

---

## 7. Structure du projet

```text
multi-agent/
├── app.py                        # Coquille Streamlit (sidebar, routage, streaming, orchestration)
├── ui/
│   ├── theme.py                  # Jetons de design, CSS global, thème Plotly, icônes de navigation
│   ├── icons.py                  # Icônes Lucide inline (SVG/masques CSS, licence ISC)
│   ├── components.py             # Composants HTML réutilisables (KPI, tableaux, callouts, flux, timeline)
│   ├── derive.py                 # Statuts réels des agents et du flux dérivés de l'état LangGraph
│   ├── state.py                  # Session, préférences persistantes, portefeuille actif, parsing JSON
│   ├── reports_lib.py            # Bibliothèque de rapports (scan reports/, parsing Markdown, fusion session)
│   └── views/
│       ├── overview.py           # Page Overview (KPI, graphiques Plotly, faits clés)
│       ├── portfolio.py          # Page Portfolio (exemple, import, aperçu déterministe)
│       ├── analysis.py           # Page Analysis (préconditions, flux, agents, résultats, onglets)
│       ├── reports.py            # Page Reports (bibliothèque, aperçu, téléchargements)
│       └── settings.py           # Page Settings (intégrations, préférences, environnement)
├── config.py                     # Settings Pydantic (env + .env), cache, erreurs de config
├── requirements.txt              # Dépendances épinglées
├── .env.example                  # Modèle de configuration (sans secrets)
├── data/
│   └── sample_portfolio.json     # Portefeuille d'exemple (8 positions, 7 secteurs)
├── models/
│   └── schemas.py                # Modèles Pydantic partagés (artefacts, décisions, rapport)
├── agents/
│   ├── supervisor.py             # Team Supervisor (actions légales, arbitrages, repli)
│   ├── read_portfolio_agent.py   # Lecture + validation du portefeuille
│   ├── search_agent.py           # Plan Tavily, collecte, synthèse citée
│   └── doc_writer_agent.py       # Rédaction, validation, export MD/PDF
├── graph/
│   ├── state.py                  # PortfolioGraphState, TraceEvent, état initial
│   ├── nodes.py                  # Nœuds du graphe et finalisation
│   └── workflow.py               # StateGraph, routage, PortfolioWorkflow, create_default_workflow
├── services/
│   ├── llm_service.py            # Construction ChatGoogleGenerativeAI
│   ├── portfolio_service.py      # Validation métier et calculs déterministes
│   ├── analysis_service.py       # Constats F#, limites, métriques indisponibles
│   ├── report_service.py         # Validation/export Markdown et PDF (ReportLab)
│   └── upload_service.py         # Import temporaire sécurisé des fichiers de l'UI
├── tools/
│   ├── tavily_tool.py            # Construction TavilySearch
│   └── portfolio_tools.py        # Lecture JSON sécurisée (taille, encodage, structure)
├── scripts/
│   ├── check_setup.py            # Vérification configuration + intégrations distantes
│   └── run_workflow.py           # Lanceur CLI (streaming de la trace)
├── reports/                      # Rapports générés (.md/.pdf ignorés par .gitignore)
└── tests/                        # Suite pytest hors ligne (310 tests : domaine, CLI, UI)
```

---

## 8. Fiabilité, sécurité et limites

### Garanties mises en œuvre

- **Aucune invention de données** : les métriques non calculables faute de cours vérifiés
  et datés sont listées comme indisponibles ; les poids et montants portent sur le coût
  d'acquisition, jamais sur une valeur de marché supposée.
- **Séparation faits / limites / recommandations** : constats internes `F#` calculés par
  code, sources web `S#` tracées avec URL, date de publication si disponible et date de
  consultation, recommandations avec références de preuves validées.
- **Pas de conseil financier** : mises en garde présentes dans le prompt de rédaction, le
  rapport validé et l'interface.
- **Routage contrôlé** : liste fermée d'actions, garde-fous de budget, remontée d'erreurs
  explicite, dégradation sans appel réseau lorsque Tavily est absent, réparation des
  sorties LLM invalides (structure, citations, références, langue).
- **Secrets** : les clés ne sont jamais affichées (objets `SecretStr`, `repr` masqué) ni
  journalisées dans les rapports.
- **Imports** : nom de fichier assaini (pas de traversée de chemin), taille limitée à
  2 Mo, dossier temporaire dédié supprimé systématiquement après exécution.

### Limites connues

- **Valorisation et performance indisponibles** : le schéma d'entrée ne contient ni cours
  actuel ni date de valorisation, et aucun cours n'est extrait des extraits de recherche.
  Les sections Performance et Recommandations s'appuient donc sur le coût d'acquisition,
  la concentration, l'ancienneté et le contexte de marché cité, en explicitant ces limites.
- **Devise et zone géographique non fournies** : les montants sont affichés sans unité
  monétaire et l'exposition par devise/zone n'est pas calculée.
- **Seuils HHI indicatifs internes** (`< 0,15` faible ; `0,15–0,25` modéré ; `> 0,25`
  élevé) : descriptifs, sans valeur réglementaire.
- **Offre gratuite Gemini** : quotas et limites de débit susceptibles de provoquer des
  erreurs `429`/timeouts ; aucune bascule automatique vers un autre fournisseur n'est
  prévue (Gemini uniquement, pas d'Ollama ni d'OpenAI).
- **PDF simplifié** : rendu ReportLab d'un sous-ensemble Markdown avec polices
  Helvetica/WinAnsi ; certains caractères Unicode exotiques sont remplacés. En cas
  d'échec PDF, le Markdown reste disponible et l'export est marqué `partial`.
- **Sélectivité de la recherche** : le plan est plafonné par `SEARCH_MAX_QUERIES`
  (8 par défaut) ; au-delà, certains symboles ou secteurs peuvent ne pas être couverts
  (`unsearched_symbols` signalé, statut `partial`). Les résultats dépendent de la qualité
  et de la fraîcheur des sources Tavily.
- **Pas de persistance de session** : l'état du workflow vit en mémoire pendant
  l'exécution ; l'interface conserve le dernier résultat dans `st.session_state` jusqu'à
  effacement ou rechargement. Les rapports exportés dans `reports/` persistent sur disque.

---

## 9. Tests et statut de vérification

### Vérifié hors ligne (19/12/2026)

| Vérification | Résultat |
|---|---|
| Suite complète `pytest -q` | **310 tests réussis** (quelques dizaines de secondes) |
| Compilation `python -m compileall` (agents, graphe, modèles, services, outils, scripts, tests) | OK |
| Démarrage du serveur Streamlit (`/_stcore/health`, page d'accueil) | HTTP 200, `ok` |
| Workflow complet de bout en bout (faux LLM/Tavily) | Statut `completed`, 5 étapes, 10 événements, rapports MD+PDF valides |
| Interface Streamlit (AppTest) | Exemple, import JSON, mode anglais sans recherche, mode dégradé sans Tavily, erreurs, streaming |
| Navigateur réel (Playwright, 1440 / 1100 / 820 / 520 px) | 5 pages sans erreur console ni débordement ; thème vérifié dans le DOM (fond `#FAF8F5`, sidebar blanche 17 % = 245 px / 1440 avec bloc bas ancré, titres 32 px, KPI 30 px, boutons primaires corail `#CC4A1F` / `#F26A3D`, badges secteur arrondis) ; sidebar repliée/dépliée ; graphiques Plotly, icônes, colonnes empilées ; exécution réelle Gemini, 4 agents, 4 onglets, import JSON assaini, dialogue de suppression, remise à zéro des préférences, téléchargements MD/PDF |
| Hygiene des données affichées | Aucune clé API, aucun chemin absolu d'export dans les résumés et la trace ; métriques indisponibles jamais inventées |

Domaines couverts par la suite : configuration et dépendances, lecture/validation du
portefeuille, service d'analyse, Search Agent (plan, citations, pannes, relances),
Document Writer (rédaction, validation, réparation, exports), Supervisor (actions
légales, arbitrages, replis), graphe LangGraph (topologie, routage, budgets, pannes,
streaming), service d'import, interface Streamlit, CLI.

### Vérifié en conditions réelles (18/12/2026)

Avec les clés renseignées dans `.env` (non versionné) :

| Vérification | Résultat |
|---|---|
| `scripts/check_setup.py` | Code 0 — Gemini `[OK]` (`gemini-3.1-flash-lite`, réponse `OK`) et Tavily `[OK]` (4 résultats) |
| Workflow réel complet fr (Tavily + `gemini-3.1-flash-lite`, `data/sample_portfolio.json`) | Statut `partial` (couverture recherche incomplète), 5 étapes, rapport français validé et exporté en MD+PDF, 9 sources externes citées |
| Workflow réel portefeuille seul en anglais (`--no-search --language en`, `gemini-3.1-flash-lite`) | Statut `completed`, 4 étapes, rapport anglais validé et exporté en MD+PDF |
| Workflow réel mode portefeuille seul fr (`--no-search`, `gemini-3.5-flash-lite`) | Statut `completed`, rapport français validé et exporté en MD+PDF |
| Incident de capacité (`503 UNAVAILABLE` répété sur `gemini-3.5-flash-lite` en mode recherche) | Relance du Writer puis arrêt propre en `failed`, sans rapport non conforme ; le même run avec `gemini-3.1-flash-lite` a abouti |
| Qualité de sortie LLM observée puis encadrée | Une sortie réelle en anglais malgré `fr` a conduit à renforcer le prompt et à ajouter le contrôle de langue bloquant ; une plage de citation mal formée `[S1-S24]` est désormais rejetée avant export |

Les tests automatisés restent entièrement hors ligne (doublures déterministes LLM,
Tavily et horloge) : ils valident le comportement de l'application, pas la qualité
rédactionnelle des réponses des services distants.

---

## 10. Dépannage

| Symptôme | Cause probable | Action |
|---|---|---|
| Invite `Welcome to Streamlit! ... Email:` au premier lancement | Onboarding initial de Streamlit | Appuyer sur **Entrée** pour ignorer (aucune adresse requise) ; le serveur démarre ensuite |
| Bouton « Lancer l'analyse » désactivé, avertissement « Clé Gemini absente » | `GEMINI_API_KEY` absente ou `.env` non chargé | Renseigner `.env`, cliquer sur « Recharger la configuration » (UI) ou relancer la CLI |
| Rapport `partial` avec recherche `failed` et « Clé Tavily absente » | Clé Tavily absente ou vide | Ajouter `TAVILY_API_KEY` dans `.env`, ou utiliser `--no-search` / désactiver la recherche |
| `404 NOT_FOUND` : `This model ... is no longer available to new users` | Ancien modèle retiré pour les nouveaux comptes (ex. `gemini-2.5-flash`) | Mettre `GEMINI_MODEL=gemini-3.1-flash-lite` (ou `gemini-3.5-flash-lite`) dans `.env` puis recharger |
| `503 UNAVAILABLE` : `This model is currently experiencing high demand` | Capacité temporaire de l'offre gratuite | Relancer plus tard ; si l'erreur persiste, essayer un autre modèle flash disponible (ex. `gemini-3.5-flash-lite`, `gemini-flash-latest`). Le workflow s'arrête proprement en `failed` sans livrer de rapport non conforme |
| Avertissement `uses fixed sampling defaults ... temperature will be ignored` | Certains modèles Gemini ignorent `LLM_TEMPERATURE` | Sans incidence : le paramètre est simplement ignoré par le modèle |
| Erreur `429` / quota Gemini | Limite de débit de l'offre gratuite atteinte | Patienter ou vérifier le quota sur Google AI Studio ; le Supervisor limite déjà les appels LLM au strict nécessaire |
| Erreurs `invalid_row` / `future_purchase_date` dans le portefeuille | Ligne non conforme au schéma ou date future | Corriger la ligne signalée (numéro, champ et message dans l'onglet Portefeuille) |
| `PDF indisponible` mais Markdown téléchargeable | Échec de génération ReportLab | Consulter `export_errors` dans l'onglet Erreurs ; le rapport Markdown reste exploitable |
| `check_setup.py` renvoie 1 | Clé renseignée mais appel distant en échec | Vérifier la clé, la connectivité réseau et les messages affichés |
| Le rapport ne couvre pas certains symboles | Plan de recherche plafonné (`SEARCH_MAX_QUERIES`) | Augmenter la limite dans `.env` (max 20) ou cibler un portefeuille plus restreint |

---

## 11. Contexte académique

Projet réalisé dans le cadre du *Mini Project 3: Implementing Multi-Agent Systems Using
LangGraph*. Il met en œuvre une orchestration réelle par `StateGraph` (arêtes
conditionnelles pilotées par le Supervisor, état partagé typé, réducteurs, streaming),
quatre agents aux responsabilités séparées, un nœud d'analyse déterministe, une
recherche web citée, un rapport validé en 7 sections exporté en Markdown et PDF, ainsi
qu'une interface Streamlit et une CLI.
