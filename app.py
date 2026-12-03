from pathlib import Path
import streamlit as st
from workspace import ui,core

st.set_page_config(page_title='JalRakshak | Water intelligence',layout='wide',initial_sidebar_state='expanded')
css=Path(__file__).resolve().parent/'assets'/'studio.css'
if css.exists(): st.markdown('<style>'+css.read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
PAGES={'Overview':ui.overview,'Detailed analytics':ui.analytics,'Risk assessment':ui.assessment,'Anomaly monitoring':ui.anomaly,'Model explainability':ui.explainability,'Assessment journal':lambda:ui.records(False),'Cloud records':lambda:ui.records(True),'AI assistant':ui.assistant,'Reports':ui.reports,'System diagnostics':ui.diagnostics,'About & methodology':ui.about}
with st.sidebar:
    st.markdown('<div class="eyebrow">Water intelligence / SDG 6</div><div class="brand">JalRakshak <small>AI</small></div>',unsafe_allow_html=True)
    st.caption('A considered approach to water monitoring.')
    st.divider()
    page=st.radio('Workspace',list(PAGES),label_visibility='collapsed')
    st.divider(); st.caption('ENVIRONMENT')
    st.write('Trusted local configuration' if core.enabled('enable_database') else 'Demonstration mode')
    st.caption('Random Forest: '+('file available' if core.locate('water_risk_model.joblib','models') else 'missing'))
    st.caption('Isolation Forest: '+('file available' if core.locate('anomaly_model.joblib','models') else 'missing'))
    st.caption('Academic prototype · human verification required')
PAGES[page]()
