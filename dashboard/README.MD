# Project 17 – Viral Epidemics: Multi-Agent Forecasting & Risk Dashboard

Streamlit dashboard integrating three AI agents to forecast epidemic waves and recommend preventive measures.

##  Agents & Roles

| Agent | Model | Role | Data file |
| :--- | :--- | :--- | :--- |
| **A** | LSTM | Forecast daily hospitalizations (France) | `data/member_a_lstm_integration.csv` |
| **B** | DistilBERT | Detect symptom tweets -> Daily Symptom Index (DSI) | `data/daily_dsi_france.csv` |
| **C** | Decision Tree | Classify risk (Low / Medium / High): baseline vs integrated | `data/member_c_integrated_results.csv`, `models/*.pkl` |

## Structure

```text
Project_17/
├── app.py
├── requirements.txt
├── README.md
├── data/
└── models/
 Run
bash
pip install -r requirements.txt
streamlit run app.py
 Pages
Overview : Métriques clés et architecture du système.

Agent A - LSTM : Comparaison des admissions réelles vs prévues.

Agent B - DistilBERT : Évolution du DSI (signaux faibles de Twitter).

Agent C - Decision Tree : Comparaison Baseline vs Integrated, matrices de confusion et importance des variables.

Integration : Chaîne complète (LSTM + DSI -> Decision Tree) avec recommandation de mesures.

 Known limitations
Agent C test set has only 14 samples, so metrics are indicative, not conclusive.

Integrated and baseline trees reach the same accuracy on this test set.

DistilBERT metrics are taken from the Member B notebook (71-tweet test set).
