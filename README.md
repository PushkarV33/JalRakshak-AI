# JalRakshak AI

**Water intelligence for a more sustainable future.**

An AI-assisted water waste risk screening and analytics platform developed as a B.Tech minor project, aligned with United Nations Sustainable Development Goal 6 — Clean Water and Sanitation.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-346B5C)
![Explainable AI](https://img.shields.io/badge/Explainable%20AI-SHAP-426F91)
![SDG 6](https://img.shields.io/badge/SDG-6-26BDE2)
![Status](https://img.shields.io/badge/Status-Academic%20prototype-A77B32)

## Overview

Water wastage can be difficult to identify when consumption and infrastructure measurements are reviewed separately. JalRakshak AI brings these indicators together in a single interactive workspace, helping users prioritize observations for further inspection and understand the factors behind model predictions.

The Integrated Edition combines an editorial, ivory-and-forest-green interface with predictive analytics, explainable AI, optional cloud services and automated reporting. It is a decision-support prototype, not a certified leakage detection system.

## Features

| Workspace | Capabilities |
|---|---|
| Overview | Eight summary indicators, consumption profiles, review priority distribution and interactive filters |
| Detailed analytics | Descriptive statistics, data quality checks, correlations, scatter plots and model feature importance |
| Risk assessment | Random Forest binary classification, higher-risk model score and inspection recommendations |
| Anomaly monitoring | Isolation Forest individual and batch CSV analysis, decision scores and exports |
| Model explainability | Local and global SHAP, waterfall and beeswarm plots, dependence analysis and contribution validation |
| Assessment journal | Session history and downloadable records |
| Cloud records | Optional Supabase PostgreSQL storage and retrieval |
| AI assistant | Optional Google Gemini model selection, connection testing, assessment context and local guidance fallback |
| Reports | Downloadable PDF assessments with optional model explanations |
| System diagnostics | Dataset, model, SHAP, PDF and external service checks |
| About & methodology | Project objectives, algorithms and limitations |

## Screenshots

<!-- Add actual application screenshots to docs/screenshots/ and uncomment the corresponding lines.
![Overview](docs/screenshots/overview.png)
![Risk assessment](docs/screenshots/risk-assessment.png)
![Model explainability](docs/screenshots/explainability.png)
-->

## Architecture

```mermaid
flowchart TD
    A[User / Streamlit workspace] --> B[Measurement validation]
    B --> C[Random Forest classifier]
    B --> D[Isolation Forest]
    C --> E[SHAP explanations]
    C --> F[Assessment journal]
    D --> G[Anomaly analysis]
    E --> H[PDF reports]
    F --> H
    G --> H
    F -. optional .-> I[Supabase PostgreSQL]
    G -. optional .-> I
    F -. opt-in context .-> J[Gemini assistant]
    J --> K[Local fallback if unavailable]
```

## Model inputs

| Feature | Meaning | Unit |
|---|---|---|
| `leakage_signals` | Reported leakage indicators | 0–10 score |
| `daily_usage_liters` | Daily water consumption | L |
| `pressure_bar` | Water pressure | bar |
| `pipe_age_years` | Infrastructure age | years |
| `repair_delay_days` | Delay in maintenance | days |
| `night_flow_liters` | Overnight water consumption | L |

The classification target is `high_water_waste_risk` (0 = lower review priority, 1 = higher review priority). Inputs must be finite and non-negative; night flow must not exceed daily usage when measured for the same day.

## Machine learning methodology

- **Random Forest:** combines decision trees to predict binary review priority and estimate the higher-risk class probability.
- **Isolation Forest:** screens for unusual measurement patterns. Its decision score is not a probability of leakage.
- **SHAP:** explains how input features contribute to the model output relative to its baseline. Contributions are checked for consistency with the explained probability.
- **Recommendations:** rule-based inspection and conservation guidance, optionally supplemented by Gemini. Neither model explanations nor recommendations establish physical causation.

The included demonstration dataset is synthetic. Refer to `model_evaluation.txt` if supplied with the trained models for the actual recorded evaluation metrics. No real-world accuracy claim is made here.

## Technology stack

| Layer | Technologies |
|---|---|
| Application | Python, Streamlit, CSS |
| Data analysis | Pandas, NumPy, SciPy |
| Machine learning | Scikit-learn, Joblib |
| Explainability | SHAP |
| Visualization | Plotly, Matplotlib |
| Optional cloud database | Supabase, PostgreSQL |
| Optional generative AI | Google Gemini API, google-genai |
| Reporting | ReportLab |
| Testing | Pytest, pypdf |
| Deployment target | Streamlit Community Cloud |

## Repository structure

```text
JalRakshak-AI/
├── app.py
├── workspace/
│   ├── __init__.py
│   ├── core.py
│   ├── ui.py
│   └── report.py
├── assets/studio.css
├── data/demo_water_risk_dataset.csv
├── models/
│   ├── water_risk_model.joblib
│   └── anomaly_model.joblib
├── database/schema.sql          # optional local cloud setup
├── tests/test_integrated.py
├── .streamlit/config.toml
├── requirements.txt
├── requirements-dev.txt
├── train_model.py
└── README.md
```

The active Integrated Edition uses `workspace/`; older `modules/` and `views/` may remain locally as legacy code. Private credentials and virtual environments are deliberately excluded.

## Getting started

Clone this repository using the URL under GitHub's **Code** menu, then open its root folder.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Visit `http://localhost:8501`. Use the Python and scikit-learn versions compatible with the saved models. Place the synthetic CSV and trusted model artifacts in the paths shown above. If models are absent, review and run the training script using the same environment before launching the app. Only load trusted Joblib artifacts.

## Optional integrations

Create `.streamlit/secrets.toml` locally. The default public demo configuration needs no credentials:

```toml
[deployment]
enable_database = false
enable_gemini = false
```

For trusted local development, configure the existing database schema and verified API credentials, then enable each service as needed:

```toml
[deployment]
enable_database = true
enable_gemini = true

[supabase]
url = "YOUR_PROJECT_URL"
key = "YOUR_PRIVATE_SERVER_KEY"

[gemini]
api_key = "YOUR_API_KEY"
model = "YOUR_SUPPORTED_MODEL"
```

Never commit this file. Gemini model availability and quota depend on the account; the assistant can list models and test connectivity. Supabase requires the `risk_assessments` and `anomaly_records` tables. Authentication and per-user authorization are not implemented; do not enable privileged database access in a public deployment.

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m compileall -q app.py workspace
python -m pytest tests/test_integrated.py -v
```

Run System diagnostics within the application and verify risk prediction, anomaly detection, SHAP, reporting and optional external services. The integrated build previously passed seven isolated backend tests with temporary synthetic models; this does not establish live service or browser compatibility.

## Deployment

The application is prepared for Streamlit Community Cloud. Connect the repository, select the `main` branch and `app.py` entry point, and choose a compatible Python version. Set both deployment flags to `false` for a public demo. Add the actual live URL here after deployment and verification.

## Limitations and responsible use

- Synthetic training data is not a substitute for field validation.
- A higher-risk score or anomaly is a screening indicator, not a confirmed leak.
- SHAP explains model behaviour rather than physical causes.
- AI guidance can be inaccurate; maintenance decisions require qualified review.
- Session history is temporary unless optional cloud storage is used.
- Live Gemini and Supabase connectivity depends on configuration and provider availability.

## Future scope

Real-world sensor datasets, IoT integration, time-series forecasting, authenticated multi-user access, location-based monitoring and maintenance workflow integration.

## Academic context

Developed as a B.Tech minor project exploring the intersection of machine learning, explainable AI, business intelligence and sustainable water management.

**JalRakshak AI — monitor responsibly, interpret transparently, conserve intelligently.**
