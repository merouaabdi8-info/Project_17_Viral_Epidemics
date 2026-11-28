from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import matplotlib.pyplot as plt
from sklearn import tree

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Viral Epidemics | Project 17",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

# Supports the recommended layout:
# Projet_17/
#   dashboard/app.py
#   data/
#   models/
# It also supports running app.py from the project root.
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"

if not DATA_DIR.exists():
    DATA_DIR = APP_DIR / "data"
if not MODELS_DIR.exists():
    MODELS_DIR = APP_DIR / "models"

LSTM_FILE = "member_a_lstm_integration.csv"
LSTM_FILE_ALTERNATIVE = "member_a_lstm_delta_integration.csv"
DSI_FILE = "daily_dsi_france.csv"
TREE_RESULTS_FILE = "member_c_integrated_results.csv"
TREE_MODEL_FILE = "member_c_integrated_model.pkl"
TREE_MODEL_FALLBACK_FILE = "member_c_baseline_model.pkl"
LSTM_MODEL_FILE = "lstm_delta_integration.keras"
LSTM_SCALER_FILE = "scaler_delta_integration.pkl"
BERT_DIR = MODELS_DIR / "distilbert_covid_symptoms"

FEATURES = [
    "adm_reelle",
    "prevision_J1",
    "tendance_7j",
    "dsi_7j",
    "vacc_complete_pour_100",
]

CLASS_NAMES = {0: "Faible", 1: "Modéré", 2: "Élevé"}
CLASS_COLORS = {
    "Faible": "#239B65",
    "Modéré": "#E6A23C",
    "Élevé": "#D64545",
}
RECOMMENDATIONS = {
    0: (
        "Surveillance habituelle ; maintenir les gestes barrières "
        "et encourager la vaccination."
    ),
    1: (
        "Vigilance ; renforcer la communication et suivre de près "
        "les admissions."
    ),
    2: (
        "Alerte ; renforcer les mesures barrières et préparer "
        "les capacités hospitalières."
    ),
}

# ============================================================
# STYLE
# ============================================================
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {
        background: #F7F9FC;
        border: 1px solid #E7ECF3;
        padding: 16px 18px;
        border-radius: 13px;
    }
    .main-title {font-size: 2.35rem; font-weight: 750; color: #172B4D;}
    .subtle {color: #718096; font-size: 0.95rem;}
    .section-note {
        background: #F3F7FC; border-left: 4px solid #3478C8;
        padding: 12px 15px; border-radius: 8px; color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data(show_spinner=False)
def load_csv(filename, date_columns=()):
    path = DATA_DIR / filename
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    for column in date_columns:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


@st.cache_resource(show_spinner=False)
def load_decision_tree(path_string):
    path = Path(path_string)
    if not path.exists():
        return None, f"Modèle introuvable : {path.name}"
    try:
        model = joblib.load(path)
        return model, None
    except Exception as exc:
        return None, f"Impossible de charger le modèle : {exc}"


@st.cache_resource(show_spinner=False)
def load_distilbert(model_directory):
    """Load the saved Member B model only when the optional dependencies exist."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        tokenizer = AutoTokenizer.from_pretrained(model_directory)
        model = AutoModelForSequenceClassification.from_pretrained(model_directory)
        model.eval()
        return (tokenizer, model, torch), None
    except Exception as exc:
        return None, str(exc)


lstm_source_file = (
    LSTM_FILE if (DATA_DIR / LSTM_FILE).exists()
    else LSTM_FILE_ALTERNATIVE if (DATA_DIR / LSTM_FILE_ALTERNATIVE).exists()
    else LSTM_FILE
)
lstm_df = load_csv(lstm_source_file, ("created_at",))
dsi_df = load_csv(DSI_FILE, ("date",))
integration_df = load_csv(TREE_RESULTS_FILE, ("date",))

tree_model_path = (
    MODELS_DIR / TREE_MODEL_FILE
    if (MODELS_DIR / TREE_MODEL_FILE).exists()
    else MODELS_DIR / TREE_MODEL_FALLBACK_FILE
)
tree_model, tree_error = load_decision_tree(str(tree_model_path))
TREE_MODEL_DISPLAY = tree_model_path.name

# ============================================================
# HELPERS
# ============================================================
def first_existing_column(frame, candidates):
    for name in candidates:
        if name in frame.columns:
            return name
    return None


def validate_columns(frame, required, label):
    missing = [column for column in required if column not in frame.columns]
    if missing:
        st.error(
            f"Colonnes manquantes dans {label} : "
            + ", ".join(missing)
        )
        return False
    return True


def safe_metric(value, decimals=2):
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}"


def risk_code(value):
    """Convert known numeric or text risk labels to the Notebook C class IDs."""
    if isinstance(value, (int, np.integer)):
        return int(value) if int(value) in CLASS_NAMES else None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        code = int(value)
        return code if code in CLASS_NAMES else None

    label = str(value).strip().lower()
    aliases = {
        "low": 0, "faible": 0,
        "medium": 1, "moderate": 1, "modere": 1, "modéré": 1,
        "high": 2, "elevated": 2, "eleve": 2, "élevé": 2,
    }
    return aliases.get(label)


def risk_name(value):
    """Display numeric Notebook classes and text labels consistently."""
    code = risk_code(value)
    if code is not None:
        return CLASS_NAMES[code]
    return str(value)


def show_missing_file(filename, folder):
    st.warning(
        f"Fichier `{filename}` introuvable dans `{folder}`. "
        "Vérifiez le nom et placez le fichier exporté du Notebook dans ce dossier."
    )


def draw_tree(model):
    classifier = model
    if hasattr(classifier, "steps"):
        classifier = classifier.steps[-1][1]
    if hasattr(classifier, "estimators_"):
        st.info("Random Forest détectée : affichage du premier arbre uniquement.")
        classifier = classifier.estimators_[0]

    names = list(getattr(classifier, "feature_names_in_", FEATURES))
    classes = list(getattr(classifier, "classes_", [0, 1, 2]))
    # Les classes du .pkl peuvent être numériques (0, 1, 2) ou textuelles
    # (Low, Moderate, High). Ne jamais forcer int() sur une étiquette texte.
    class_labels = [risk_name(value) for value in classes]

    fig, ax = plt.subplots(figsize=(18, 9))
    tree.plot_tree(
        classifier,
        feature_names=names,
        class_names=class_labels,
        filled=True,
        rounded=True,
        fontsize=9,
        max_depth=3,
        ax=ax,
    )
    ax.set_title("Arbre de décision – niveau d'alerte à J+7", fontsize=15)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def predict_risk(model, values):
    if model is None:
        raise RuntimeError(
            "Le modèle Decision Tree (.pkl) n'est pas disponible."
        )
    classifier = model
    if hasattr(classifier, "steps"):
        classifier = classifier.steps[-1][1]

    input_frame = pd.DataFrame([values], columns=FEATURES)
    raw_prediction = classifier.predict(input_frame)[0]
    prediction = risk_code(raw_prediction)
    if prediction is None:
        raise ValueError(
            f"Classe prédite non reconnue : {raw_prediction!r}. "
            "Classes attendues : Faible/Low, Modéré/Moderate ou Élevé/High."
        )

    confidence = None
    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(input_frame)[0]
        confidence = float(np.max(probabilities))

    return prediction, confidence


def build_integration_data():
    """Use Member C's exported integration result as the authoritative merged data."""
    if integration_df is None:
        return None
    required = [
        "date", "adm_reelle", "adm_prevue", "total_tweets",
        "symptom_tweets", "dsi_7j", "vacc_complete_pour_100",
        "niveau_J7", "niveau_predit", "recommandation",
    ]
    if not all(column in integration_df.columns for column in required):
        return None
    return integration_df.copy()


# ============================================================
# NAVIGATION
# ============================================================
PAGES = [
    "Overview",
    "Agent A - LSTM",
    "Agent B - DistilBERT",
    "Agent C - Decision Tree",
    "Integration",
]

with st.sidebar:
    st.markdown("## 🦠 Project 17")
    st.caption("Viral Epidemics Prediction")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("Multi-Agent Architecture")
    st.markdown(
        "- **Agent A:** LSTM\n"
        "- **Agent B:** DistilBERT\n"
        "- **Agent C:** Decision Tree"
    )
    st.divider()
    st.caption("France · Integration period: 26 Apr – 27 Jun 2021")

st.markdown(
    '<div class="main-title">🦠 Viral Epidemics Prediction Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtle">Project 17 · LSTM • DistilBERT • Decision Tree</div>',
    unsafe_allow_html=True,
)
st.write("")

# ============================================================
# OVERVIEW
# ============================================================
if page == "Overview":
    st.header("Project Overview")
    st.markdown(
        """
        <div class="section-note">
        Système multi-agents destiné à analyser les admissions hospitalières,
        les signaux de symptômes issus de Twitter et les indicateurs de vaccination
        afin d'estimer un niveau d'alerte à sept jours.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Agents", "3")
    c2.metric("Période d'intégration", "63 jours")
    c3.metric("Jours DSI disponibles", str(len(dsi_df)) if dsi_df is not None else "—")
    c4.metric(
        "Observations arbre",
        str(len(integration_df)) if integration_df is not None else "—",
    )

    st.subheader("Architecture multi-agents")
    a, b, c = st.columns(3)
    with a:
        st.markdown("### 🔵 Agent A")
        st.markdown("**LSTM – Admissions**")
        st.caption("Prévision des admissions hospitalières.")
        if lstm_df is not None:
            st.success("Export CSV disponible")
        else:
            st.warning("Export CSV manquant")
    with b:
        st.markdown("### 🟣 Agent B")
        st.markdown("**DistilBERT – Twitter**")
        st.caption("Classification des tweets liés aux symptômes et calcul du DSI.")
        if dsi_df is not None:
            st.success("Export DSI disponible")
        else:
            st.warning("Export DSI manquant")
    with c:
        st.markdown("### 🟠 Agent C")
        st.markdown("**Decision Tree – Risque**")
        st.caption("Classification du niveau d'alerte à J+7.")
        if tree_model is not None and integration_df is not None:
            st.success("Modèle et résultats disponibles")
        else:
            st.warning("Modèle ou résultats manquants")

    st.subheader("Indicateurs clés des exports")
    if lstm_df is not None:
        actual_col = "actual_weekly_hosp_admissions"
        pred_col = "predicted_weekly_hosp_admissions"
        if validate_columns(lstm_df, [actual_col, pred_col], LSTM_FILE):
            errors = (
                pd.to_numeric(lstm_df[actual_col], errors="coerce")
                - pd.to_numeric(lstm_df[pred_col], errors="coerce")
            ).dropna()
            mae = errors.abs().mean()
            rmse = np.sqrt((errors ** 2).mean())
            k1, k2, k3 = st.columns(3)
            k1.metric("LSTM MAE", safe_metric(mae))
            k2.metric("LSTM RMSE", safe_metric(rmse))
            k3.metric("LSTM observations", str(len(errors)))
    else:
        show_missing_file(LSTM_FILE, DATA_DIR)

    st.subheader("Période et limites")
    st.markdown(
        """
        - La période commune utilisée pour l'intégration va du **26 avril au 27 juin 2021**.
        - Le modèle de l'arbre est entraîné sur 56 observations utilisables pour la cible à J+7.
        - Les niveaux d'alerte sont des catégories conventionnelles construites dans le Notebook C.
        - Le DSI est un indicateur exploratoire calculé à partir des tweets classés ; il ne constitue pas une mesure clinique.
        - Les recommandations sont indicatives et ne remplacent pas une décision de santé publique.
        """
    )

# ============================================================
# AGENT A – LSTM
# ============================================================
elif page == "Agent A - LSTM":
    st.header("Agent A – Prévision des admissions hospitalières")
    st.caption("Modèle : LSTM-delta · France · cible : weekly_hosp_admissions")

    if lstm_df is None:
        show_missing_file(LSTM_FILE, DATA_DIR)
    elif validate_columns(
        lstm_df,
        [
            "created_at",
            "actual_weekly_hosp_admissions",
            "predicted_weekly_hosp_admissions",
        ],
        LSTM_FILE,
    ):
        frame = lstm_df.copy()
        frame["created_at"] = pd.to_datetime(frame["created_at"], errors="coerce")
        frame = frame.dropna(subset=["created_at"]).sort_values("created_at")
        actual = pd.to_numeric(frame["actual_weekly_hosp_admissions"], errors="coerce")
        predicted = pd.to_numeric(frame["predicted_weekly_hosp_admissions"], errors="coerce")
        valid = actual.notna() & predicted.notna()
        frame = frame.loc[valid].copy()
        actual = actual.loc[valid]
        predicted = predicted.loc[valid]
        errors = actual - predicted

        mae = errors.abs().mean()
        rmse = np.sqrt((errors ** 2).mean())
        nonzero = actual.abs() > 1e-9
        mape = (
            (errors[nonzero].abs() / actual[nonzero].abs()).mean() * 100
            if nonzero.any() else np.nan
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("MAE", safe_metric(mae))
        k2.metric("RMSE", safe_metric(rmse))
        k3.metric("MAPE", f"{mape:.2f}%" if pd.notna(mape) else "—")
        k4.metric("Observations test", str(len(frame)))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=frame["created_at"], y=actual, mode="lines+markers",
            name="Admissions réelles", line=dict(color="#1769AA", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=frame["created_at"], y=predicted, mode="lines+markers",
            name="Prédictions LSTM", line=dict(color="#55B5F2", width=2),
        ))
        fig.update_layout(
            title="Admissions réelles vs prédites",
            xaxis_title="Date",
            yaxis_title="Admissions hospitalières",
            height=480,
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Afficher les prédictions exportées"):
            display = frame[
                ["created_at", "actual_weekly_hosp_admissions",
                 "predicted_weekly_hosp_admissions"]
            ].copy()
            display["Erreur absolue"] = (
                display["actual_weekly_hosp_admissions"]
                - display["predicted_weekly_hosp_admissions"]
            ).abs()
            st.dataframe(display, use_container_width=True, hide_index=True)

        st.info(
            "Résultats du Notebook A sur la période d'intégration : "
            "MAE = 94.40, RMSE = 143.31 et MAPE = 2.29 %. "
            "Les métriques ci-dessus sont recalculées à partir du CSV chargé."
        )

        with st.expander("À propos du modèle sauvegardé"):
            model_path = MODELS_DIR / LSTM_MODEL_FILE
            scaler_path = MODELS_DIR / LSTM_SCALER_FILE
            st.write(f"Modèle Keras : {'présent' if model_path.exists() else 'non copié'}")
            st.write(f"Scaler : {'présent' if scaler_path.exists() else 'non copié'}")
            st.caption(
                "Le graphique et les métriques utilisent les prédictions déjà exportées "
                "par le Notebook. Cette page ne réentraîne pas le LSTM."
            )

# ============================================================
# AGENT B – DISTILBERT
# ============================================================
elif page == "Agent B - DistilBERT":
    st.header("Agent B – Analyse des symptômes sur Twitter")
    st.caption("DistilBERT · tweets en anglais localisés en France · Daily Symptom Index")

    if dsi_df is None:
        show_missing_file(DSI_FILE, DATA_DIR)
    elif validate_columns(
        dsi_df,
        ["date", "total_tweets", "symptom_tweets", "DSI_France"],
        DSI_FILE,
    ):
        frame = dsi_df.copy().sort_values("date")
        frame["total_tweets"] = pd.to_numeric(frame["total_tweets"], errors="coerce")
        frame["symptom_tweets"] = pd.to_numeric(frame["symptom_tweets"], errors="coerce")
        frame["DSI_France"] = pd.to_numeric(frame["DSI_France"], errors="coerce")

        total_tweets = int(frame["total_tweets"].sum())
        symptom_tweets = int(frame["symptom_tweets"].sum())
        reliable_days = (
            int(frame["fiable"].astype(bool).sum())
            if "fiable" in frame.columns else None
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Jours avec tweets", str(len(frame)))
        k2.metric("Tweets analysés", f"{total_tweets:,}")
        k3.metric("Tweets classés symptômes", f"{symptom_tweets:,}")
        k4.metric("Jours fiables (≥ 5 tweets)", str(reliable_days) if reliable_days is not None else "—")

        fig = px.line(
            frame, x="date", y="DSI_France", markers=True,
            labels={"date": "Date", "DSI_France": "DSI (%)"},
            title="Daily Symptom Index – France",
        )
        fig.update_traces(line=dict(color="#3478C8", width=2))
        fig.update_layout(height=450, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        if "fiable" in frame.columns:
            st.caption(
                "Le Notebook B considère un jour comme fiable lorsque le nombre "
                "de tweets est supérieur ou égal à 5."
            )
            reliable = frame[frame["fiable"].astype(bool)]
            st.metric("DSI moyen des jours fiables", safe_metric(reliable["DSI_France"].mean()) + " %")

        st.subheader("Volume quotidien des tweets")
        volume_fig = go.Figure()
        volume_fig.add_bar(
            x=frame["date"], y=frame["total_tweets"],
            name="Tous les tweets", marker_color="#A9C8E8",
        )
        volume_fig.add_bar(
            x=frame["date"], y=frame["symptom_tweets"],
            name="Tweets symptômes", marker_color="#6B5DD3",
        )
        volume_fig.update_layout(
            barmode="overlay", height=360,
            xaxis_title="Date", yaxis_title="Nombre de tweets",
        )
        st.plotly_chart(volume_fig, use_container_width=True)

        with st.expander("Afficher les données quotidiennes DSI"):
            st.dataframe(frame, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Tester le modèle DistilBERT sur un texte")
    st.caption(
        "Cette fonction nécessite le dossier `models/distilbert_covid_symptoms/` "
        "exporté par le Notebook B et les bibliothèques torch et transformers."
    )
    tweet_text = st.text_area(
        "Texte du tweet (anglais, comme les données d'entraînement)",
        placeholder="I have a fever and a persistent cough...",
        height=100,
    )
    if st.button("Analyser le texte", type="primary", key="predict_tweet"):
        if not tweet_text.strip():
            st.warning("Saisissez un texte avant de lancer la classification.")
        elif not BERT_DIR.exists():
            st.error(
                f"Modèle DistilBERT introuvable : {BERT_DIR}. "
                "Copiez le dossier exporté par le Notebook B dans models/."
            )
        else:
            with st.spinner("Classification en cours..."):
                bundle, error = load_distilbert(str(BERT_DIR))
                if bundle is None:
                    st.error(
                        "Chargement DistilBERT impossible. Vérifiez les dépendances "
                        f"et les fichiers du modèle. Détail : {error}"
                    )
                else:
                    tokenizer, model, torch = bundle
                    inputs = tokenizer(
                        tweet_text, truncation=True, padding=True,
                        max_length=128, return_tensors="pt",
                    )
                    model_device = next(model.parameters()).device
                    inputs = {key: value.to(model_device) for key, value in inputs.items()}
                    with torch.no_grad():
                        logits = model(**inputs).logits
                        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    predicted_class = int(np.argmax(probabilities))
                    label = "Symptôme" if predicted_class == 1 else "Non-symptôme"
                    st.success(f"Classe prédite : **{label}**")
                    st.metric("Score du modèle pour la classe prédite", f"{probabilities[predicted_class] * 100:.1f}%")
                    st.caption(
                        "Score softmax du modèle, pas une probabilité clinique calibrée."
                    )

    st.info(
        "Limite méthodologique : le DSI est calculé à partir des classes prédites "
        "par DistilBERT. Le Notebook B prévoit également une vérification manuelle "
        "d'un échantillon de prédictions positives ; consultez cette validation "
        "avant d'interpréter le DSI comme un signal épidémiologique."
    )

# ============================================================
# AGENT C – DECISION TREE
# ============================================================
elif page == "Agent C - Decision Tree":
    st.header("Agent C – Classification du niveau de risque")
    st.caption("DecisionTreeClassifier · cible : niveau d'alerte à J+7")

    if tree_model is None:
        st.error(tree_error or "Le modèle Decision Tree n'est pas disponible.")
        st.caption(
            f"Placez `{TREE_MODEL_FILE}` ou `{TREE_MODEL_FALLBACK_FILE}` dans `{MODELS_DIR}`."
        )
    else:
        st.success(f"Modèle chargé : {TREE_MODEL_DISPLAY}")
        st.subheader("Visualisation de l'arbre entraîné")
        try:
            draw_tree(tree_model)
        except Exception as exc:
            st.error(f"Erreur pendant l'affichage de l'arbre : {exc}")

        st.divider()
        st.subheader("Simulateur de risque – prédiction par le modèle .pkl")
        st.markdown(
            "Saisissez les **cinq variables d'entrée** utilisées par le Notebook C. "
            "La prédiction est effectuée par le modèle sauvegardé, et non par des règles codées à la main."
        )

        historical = build_integration_data()
        default_row = historical.iloc[-1] if historical is not None and len(historical) else None

        with st.form("risk_simulator"):
            col1, col2, col3 = st.columns(3)
            adm_reelle = col1.number_input(
                "Admissions réelles",
                min_value=0.0,
                value=float(default_row["adm_reelle"]) if default_row is not None else 3000.0,
                step=100.0,
            )
            prevision_j1 = col2.number_input(
                "Prévision LSTM (J+1)",
                min_value=0.0,
                value=float(default_row["adm_prevue"]) if default_row is not None else 3000.0,
                step=100.0,
            )
            tendance_7j = col3.number_input(
                "Tendance hospitalière (7 jours)",
                value=0.0 if default_row is None else float(
                    (default_row["adm_reelle"] / historical.iloc[-8]["adm_reelle"] - 1)
                    if len(historical) >= 8 and historical.iloc[-8]["adm_reelle"] != 0
                    else 0.0
                ),
                step=0.01,
                format="%.4f",
            )
            col4, col5 = st.columns(2)
            dsi_7j = col4.number_input(
                "DSI glissant (7 jours, %)",
                min_value=0.0, max_value=100.0,
                value=float(default_row["dsi_7j"]) if default_row is not None else 0.0,
                step=0.5,
            )
            vaccination = col5.number_input(
                "Vaccination complète (pour 100 habitants)",
                min_value=0.0, max_value=100.0,
                value=float(default_row["vacc_complete_pour_100"]) if default_row is not None else 0.0,
                step=0.1,
            )
            submitted = st.form_submit_button("Calculer le niveau de risque", type="primary")

        if submitted:
            input_values = {
                "adm_reelle": adm_reelle,
                "prevision_J1": prevision_j1,
                "tendance_7j": tendance_7j,
                "dsi_7j": dsi_7j,
                "vacc_complete_pour_100": vaccination,
            }
            try:
                predicted_class, confidence = predict_risk(tree_model, input_values)
                label = CLASS_NAMES.get(predicted_class, f"Classe {predicted_class}")
                st.markdown(f"### Niveau prédit à J+7 : :{ {'Faible':'green','Modéré':'orange','Élevé':'red'}.get(label,'blue')}[{label}]")
                st.info(RECOMMENDATIONS.get(predicted_class, "Aucune recommandation disponible pour cette classe."))
                if confidence is not None:
                    st.metric("Confiance interne (probabilité de feuille)", f"{confidence * 100:.1f}%")
                st.caption(
                    "Cette sortie reproduit la prédiction du modèle sur les valeurs saisies. "
                    "Elle ne constitue pas une alerte sanitaire validée."
                )
            except Exception as exc:
                st.error(f"Prédiction impossible : {exc}")

        if integration_df is not None and "niveau_predit" in integration_df.columns:
            st.divider()
            st.subheader("Résultats historiques exportés par le Notebook C")
            hist = integration_df.copy()
            hist["Niveau prédit"] = hist["niveau_predit"].map(risk_name)
            st.dataframe(
                hist[[
                    "date", "adm_reelle", "adm_prevue", "dsi_7j",
                    "vacc_complete_pour_100", "Niveau prédit",
                    "recommandation",
                ]],
                use_container_width=True,
                hide_index=True,
            )

# ============================================================
# MULTI-AGENT INTEGRATION
# ============================================================
elif page == "Integration":
    st.header("Intégration multi-agents")
    st.caption("Résultats intégrés exportés directement par le Notebook C")

    merged = build_integration_data()
    if merged is None:
        show_missing_file(TREE_RESULTS_FILE, DATA_DIR)
        st.info(
            "Le Notebook C exporte ce fichier après avoir fusionné les prédictions "
            "LSTM, le DSI Twitter et les données de vaccination."
        )
    else:
        merged = merged.sort_values("date").copy()
        merged["Niveau prédit"] = merged["niveau_predit"].map(risk_name)
        merged["Niveau réel J+7"] = merged["niveau_J7"].map(risk_name)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Jours intégrés", str(len(merged)))
        k2.metric("Tweets analysés (période)", f"{int(merged['total_tweets'].sum()):,}")
        k3.metric("Tweets symptômes (période)", f"{int(merged['symptom_tweets'].sum()):,}")
        k4.metric("DSI moyen glissant", safe_metric(merged["dsi_7j"].mean()) + " %")

        st.subheader("Évolution des admissions, DSI et niveau de risque")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=merged["date"], y=merged["adm_prevue"],
            mode="lines", name="Prévision LSTM",
            line=dict(color="#1769AA", width=2.5),
        ))
        fig.add_trace(go.Bar(
            x=merged["date"], y=merged["dsi_7j"],
            name="DSI glissant (%)", yaxis="y2",
            marker_color="rgba(91, 177, 235, 0.45)",
        ))
        marker_colors = [
            CLASS_COLORS.get(name, "#777777") for name in merged["Niveau prédit"]
        ]
        fig.add_trace(go.Scatter(
            x=merged["date"], y=merged["adm_prevue"],
            mode="markers", name="Niveau de risque prédit",
            marker=dict(
                size=10, color=marker_colors,
                line=dict(width=1, color="#263238"),
            ),
        ))
        fig.update_layout(
            height=520,
            xaxis_title="Date",
            yaxis=dict(title="Admissions hospitalières"),
            yaxis2=dict(
                title="DSI (%)", overlaying="y", side="right",
                rangemode="tozero",
            ),
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Répartition des niveaux prédits")
            counts = merged["Niveau prédit"].value_counts().reindex(
                ["Faible", "Modéré", "Élevé"], fill_value=0
            )
            risk_fig = px.bar(
                x=counts.index, y=counts.values,
                labels={"x": "Niveau", "y": "Nombre de jours"},
                color=counts.index,
                color_discrete_map=CLASS_COLORS,
            )
            risk_fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(risk_fig, use_container_width=True)
        with right:
            st.subheader("Comparaison des niveaux")
            comparison = (
                merged.groupby(["Niveau réel J+7", "Niveau prédit"])
                .size().reset_index(name="Nombre")
            )
            comparison_fig = px.bar(
                comparison, x="Niveau réel J+7", y="Nombre",
                color="Niveau prédit", barmode="group",
                category_orders={
                    "Niveau réel J+7": ["Faible", "Modéré", "Élevé"],
                    "Niveau prédit": ["Faible", "Modéré", "Élevé"],
                },
                color_discrete_map=CLASS_COLORS,
            )
            comparison_fig.update_layout(height=350)
            st.plotly_chart(comparison_fig, use_container_width=True)

        st.subheader("Tableau de décision intégré")
        st.dataframe(
            merged[[
                "date", "adm_reelle", "adm_prevue", "total_tweets",
                "symptom_tweets", "dsi_7j", "vacc_complete_pour_100",
                "Niveau réel J+7", "Niveau prédit", "recommandation",
            ]],
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = merged.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Télécharger les résultats intégrés (CSV)",
            data=csv_bytes,
            file_name="member_c_integrated_results_dashboard.csv",
            mime="text/csv",
        )

        st.warning(
            "Interprétation : le Notebook C indique que les niveaux d'alerte sont "
            "des catégories conventionnelles, et que l'arbre final est ajusté sur "
            "les données intégrées. L'accuracy sur les données d'entraînement "
            "n'est pas une mesure de performance future. Les recommandations "
            "restent indicatives."
        )

# ============================================================
# FOOTER / DATA STATUS
# ============================================================
st.divider()
with st.expander("État des fichiers chargés"):
    status = pd.DataFrame(
        [
            ["Member A – LSTM CSV", lstm_source_file, "Disponible" if lstm_df is not None else "Manquant"],
            ["Member B – DSI CSV", DSI_FILE, "Disponible" if dsi_df is not None else "Manquant"],
            ["Member C – résultats intégrés", TREE_RESULTS_FILE, "Disponible" if integration_df is not None else "Manquant"],
            ["Member C – modèle .pkl", TREE_MODEL_DISPLAY, "Disponible" if tree_model is not None else "Manquant"],
            ["Member A – modèle Keras", LSTM_MODEL_FILE, "Disponible" if (MODELS_DIR / LSTM_MODEL_FILE).exists() else "Non copié"],
            ["Member A – scaler", LSTM_SCALER_FILE, "Disponible" if (MODELS_DIR / LSTM_SCALER_FILE).exists() else "Non copié"],
            ["Member B – DistilBERT", "distilbert_covid_symptoms/", "Disponible" if BERT_DIR.exists() else "Non copié"],
        ],
        columns=["Agent / ressource", "Nom du fichier", "État"],
    )
    st.dataframe(status, use_container_width=True, hide_index=True)

st.caption(
    "Projet 17 · Viral Epidemics Prediction · Démonstration académique "
    "— les résultats affichés proviennent des exports des Notebooks."
)
