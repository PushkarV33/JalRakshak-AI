"""Integrated editorial dashboard. All interactions use native Streamlit widgets."""
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from . import core as c

GREEN='#346B5C'; RED='#A94D3E'; GOLD='#A77B32'; INK='#252C29'; BLUE='#426F91'; GREY='#8B938D'; PAPER='#F8F7F3'
PALETTE={'Lower review priority':GREEN,'Higher review priority':RED,'Typical pattern':GREEN,'Unusual pattern':RED,'Unknown':GREY}
NAMES=dict(zip(c.FEATURES,c.LABELS))

def heading(kicker,title,description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>',unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="lede">{description}</div>',unsafe_allow_html=True)

def chart(fig,key,height=320):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=12,r=12,t=28,b=42),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(color=INK,size=12),legend=dict(orientation='h',y=-.23),hoverlabel=dict(bgcolor='#FFFFFF',font_color=INK))
    fig.update_xaxes(gridcolor='#E5E6DE',automargin=True)
    fig.update_yaxes(gridcolor='#E5E6DE',automargin=True)
    st.plotly_chart(fig,key=key,use_container_width=True,theme=None,config={'displaylogo':False,'scrollZoom':False})

def export(df,name,key):
    st.download_button('Export CSV',df.to_csv(index=False).encode('utf-8'),name,'text/csv',key=key)

def local_error(e):
    st.error(f'{type(e).__name__}: {e}')

def remote_error(e):
    st.warning('Cloud operation failed: '+c.safe_error(e)+'. Verify the project URL, key, table schema and permissions.')

def history(): return st.session_state.setdefault('studio_history',[])
def latest(): return history()[-1] if history() else None

def measurements(key,defaults=None):
    v=defaults or dict(zip(c.FEATURES,[3.,650.,4.,12,3,45.]))
    a,b=st.columns(2)
    with a:
        leak=st.slider('Reported leakage signals (0–10)',0.,10.,float(v['leakage_signals']),.5,key=key+'leak')
        use=st.number_input('Daily water use (L)',min_value=0.,value=float(v['daily_usage_liters']),step=25.,key=key+'use')
        pressure=st.number_input('Water pressure (bar)',min_value=0.,value=float(v['pressure_bar']),step=.1,key=key+'pressure')
    with b:
        age=st.number_input('Pipe age (years)',min_value=0,value=int(v['pipe_age_years']),key=key+'age')
        delay=st.number_input('Repair delay (days)',min_value=0,value=int(v['repair_delay_days']),key=key+'delay')
        night=st.number_input('Night flow (L)',min_value=0.,value=float(v['night_flow_liters']),step=5.,key=key+'night')
    return dict(zip(c.FEATURES,[leak,use,pressure,age,delay,night]))

def select_input(key):
    use=st.checkbox('Use latest risk assessment',value=bool(latest()),disabled=not bool(latest()),key=key+'latest')
    return use

def readings(v):
    return pd.DataFrame({'Measurement':c.LABELS,'Reading':[f'{float(v[k]):g} {u}' for k,u in zip(c.FEATURES,c.UNITS)]})

def standardized(df):
    df=df.copy().rename(columns={c.TARGET:'risk_class'})
    for k in c.FEATURES+['risk_score','risk_class']:
        df[k]=pd.to_numeric(df[k],errors='coerce') if k in df else np.nan
    df['risk_score']=df.risk_score.where(df.risk_score.between(0,100))
    df['priority']=df.risk_class.map({0:'Lower review priority',1:'Higher review priority'}).fillna('Unknown')
    if 'location' in df: df['location']=df.location.fillna('Not recorded').astype(str)
    if 'created_at' in df: df['day']=pd.to_datetime(df.created_at,utc=True,errors='coerce').dt.date
    return df

def source_data(source):
    if source=='Session assessments': return pd.DataFrame(history())
    if source=='Cloud records': return c.fetch('risk_assessments')
    return c.dataset()

def data_controls(key):
    sources=['Synthetic dataset','Session assessments']+(['Cloud records'] if c.enabled('enable_database') else [])
    source=st.radio('Data source',sources,horizontal=True,key=key+'source')
    try: raw=source_data(source)
    except Exception as e:
        if source=='Cloud records': remote_error(e)
        else: local_error(e)
        return pd.DataFrame(),source
    if raw.empty: st.info('No records in this source. Run an assessment or choose the synthetic dataset.'); return raw,source
    df=standardized(raw)
    if source=='Synthetic dataset': st.caption('Synthetic demonstration labels, not live predictions. Dates and locations are not invented.')
    elif source=='Cloud records': st.caption('Up to 1,000 recent cloud records.')
    with st.expander('Filter observations',expanded=True):
        a,b,d=st.columns(3)
        priority=a.multiselect('Review priority',list(df.priority.unique()),key=key+'priority'+source)
        locations=b.multiselect('Location',sorted(df.location.unique()),key=key+'loc'+source) if 'location' in df else []
        if 'day' in df and df.day.notna().any():
            dates=df.day.dropna(); start,end=dates.min(),dates.max()
            if start!=end:
                span=d.date_input('Assessment period',(start,end),min_value=start,max_value=end,key=key+'date'+source)
                if isinstance(span,(tuple,list)) and len(span)==2: df=df[df.day.between(*span)]
        else: d.caption('Date filter unavailable for this source.')
        if priority: df=df[df.priority.isin(priority)]
        if locations: df=df[df.location.isin(locations)]
        lo,hi=df.daily_usage_liters.min(),df.daily_usage_liters.max()
        if pd.notna(lo) and pd.notna(hi) and np.isfinite([lo,hi]).all() and lo<hi:
            bounds=st.slider('Daily water use (L)',float(lo),float(hi),(float(lo),float(hi)),key=key+'range'+source+str((lo,hi)))
            df=df[df.daily_usage_liters.between(*bounds)]
    return df,source

def metrics(df):
    high=int((df.risk_class==1).sum()); low=int((df.risk_class==0).sum()); known=high+low
    a,b,d,e=st.columns(4)
    a.metric('Observations',f'{len(df):,}'); b.metric('Higher priority',f'{high:,}',f'{high/known:.1%} of classified' if known else None,delta_color='off')
    avg=df.daily_usage_liters.mean(); score=df.risk_score.mean()
    d.metric('Mean daily use',f'{avg:,.0f} L' if pd.notna(avg) else '—'); e.metric('Mean model score',f'{score:.1f}%' if pd.notna(score) else '—')
    a,b,d,e=st.columns(4)
    a.metric('Lower priority',f'{low:,}'); night=df.night_flow_liters.mean(); b.metric('Mean night flow',f'{night:,.1f} L' if pd.notna(night) else '—'); delay=df.repair_delay_days.mean(); d.metric('Mean repair delay',f'{delay:.1f} d' if pd.notna(delay) else '—'); pressure=df.pressure_bar.mean(); e.metric('Mean pressure',f'{pressure:.2f} bar' if pd.notna(pressure) else '—')
    st.caption('Metrics reflect the selected source and filters. Model scores are not validated physical leakage probabilities.')

def overview():
    heading('01 / Workspace','Water, in perspective.','A considered view of water use, infrastructure and screening priorities. Explore the evidence before deciding what needs attention.')
    df,source=data_controls('ov_')
    if df.empty: return
    metrics(df); st.divider()
    left,right=st.columns([1.65,1])
    with left:
        st.subheader('Consumption profile')
        if 'day' in df and df.day.notna().any():
            trend=df.groupby('day',as_index=False).daily_usage_liters.mean(); fig=px.area(trend,x='day',y='daily_usage_liters',markers=True,color_discrete_sequence=[GREEN],labels={'day':'Date','daily_usage_liters':'Mean daily use (L)'})
        else: fig=px.histogram(df,x='daily_usage_liters',nbins=24,color_discrete_sequence=[GREEN],labels={'daily_usage_liters':'Daily use (L)'})
        chart(fig,'ov_consumption')
    with right:
        st.subheader('Screening priorities'); counts=df.priority.value_counts().rename_axis('Priority').reset_index(name='Records'); fig=px.pie(counts,names='Priority',values='Records',hole=.72,color='Priority',color_discrete_map=PALETTE); fig.update_traces(textinfo='percent'); fig.add_annotation(text=f'{len(df):,}<br>records',x=.5,y=.5,showarrow=False,font_size=15); chart(fig,'ov_pie')
    st.divider(); left,right=st.columns(2)
    with left:
        st.subheader('Overnight demand'); chart(px.scatter(df,x='daily_usage_liters',y='night_flow_liters',color='priority',color_discrete_map=PALETTE,labels={'daily_usage_liters':'Daily use (L)','night_flow_liters':'Night flow (L)','priority':'Priority'}),'ov_scatter')
    with right:
        st.subheader('Infrastructure profile'); feature=st.selectbox('Indicator',c.FEATURES,format_func=NAMES.get,key='ov_feature'); chart(px.box(df,x='priority',y=feature,color='priority',color_discrete_map=PALETTE,labels={feature:NAMES[feature],'priority':'Priority'}),'ov_box')
    if 'location' in df and df.risk_score.notna().any():
        st.divider(); st.subheader('Review priority by location'); loc=df.groupby('location',as_index=False).risk_score.mean().dropna().sort_values('risk_score'); chart(px.bar(loc,x='risk_score',y='location',orientation='h',color_discrete_sequence=[GREEN],labels={'risk_score':'Mean model score (%)','location':'Location'}),'ov_location')
    st.divider(); st.subheader('Underlying observations'); display_records(df,'ov')

def display_records(df,key):
    cols=[k for k in ['location','created_at',*c.FEATURES,'risk_score','priority'] if k in df]
    view=df[cols].rename(columns={**NAMES,'location':'Location','created_at':'Assessment time','risk_score':'Model score (%)','priority':'Review priority'})
    st.dataframe(view,hide_index=True,use_container_width=True,column_config={'Model score (%)':st.column_config.ProgressColumn('Model score (%)',min_value=0,max_value=100,format='%.1f%%')}); export(df,'jalrakshak_records.csv',key+'export')

def analytics():
    heading('02 / Evidence','Consumption & infrastructure','Explore distributions, relationships, model performance and feature importance in one dedicated analytical workspace.')
    df,source=data_controls('analytics_')
    if df.empty: return
    metrics(df)
    a,b,d=st.tabs(['Relationships','Data quality & statistics','Model evaluation'])
    with a:
        left,right=st.columns(2)
        with left:
            st.subheader('Parameter relationships'); x=st.selectbox('Horizontal axis',c.FEATURES,index=1,format_func=NAMES.get,key='ana_x'); y=st.selectbox('Vertical axis',c.FEATURES,index=5,format_func=NAMES.get,key='ana_y'); chart(px.scatter(df,x=x,y=y,color='priority',color_discrete_map=PALETTE,labels=NAMES),'ana_scatter')
        with right:
            st.subheader('Distribution by review priority'); f=st.selectbox('Measurement',c.FEATURES,format_func=NAMES.get,key='ana_hist_f'); chart(px.histogram(df,x=f,color='priority',barmode='overlay',opacity=.65,color_discrete_map=PALETTE,labels=NAMES),'ana_hist')
        st.subheader('Correlation matrix')
        if len(df)>=2:
            corr=df[c.FEATURES].corr(); fig=go.Figure(go.Heatmap(z=corr.to_numpy(),x=c.LABELS,y=c.LABELS,zmin=-1,zmax=1,colorscale=[RED,PAPER,GREEN],text=corr.round(2).to_numpy(),texttemplate='%{text}')); chart(fig,'ana_corr',430)
        else: st.info('At least two observations are required.')
        st.caption('Correlation does not establish causation; missing or constant variables may have undefined correlations.')
    with b:
        st.subheader('Descriptive statistics'); summary=df[c.FEATURES].describe().T.rename(index=NAMES); st.dataframe(summary.round(2),use_container_width=True); export(summary.reset_index(),'descriptive_statistics.csv','summary_csv')
        st.subheader('Data quality'); valid,rejected=c.valid_rows(df); a1,b1,d1=st.columns(3); a1.metric('Valid measurements',len(valid)); b1.metric('Invalid measurements',rejected); d1.metric('Duplicate feature rows',int(df[c.FEATURES].duplicated().sum())); st.dataframe(df[c.FEATURES].isna().sum().rename('Missing values').rename(index=NAMES).to_frame(),use_container_width=True)
    with d:
        try:
            m=c.model(); names=list(getattr(m,'feature_names_in_',c.FEATURES)); imp=pd.DataFrame({'Feature':[NAMES.get(k,k) for k in names],'Importance':m.feature_importances_}).sort_values('Importance'); st.subheader('Random Forest feature importance'); chart(px.bar(imp,x='Importance',y='Feature',orientation='h',color_discrete_sequence=[GREEN]),'ana_importance'); st.caption('Impurity-based feature importance, not SHAP or causal effects.'); st.write(f'**Trees:** {len(m.estimators_)} · **Input features:** {m.n_features_in_} · **Classes:** {list(m.classes_)}')
        except Exception as e: local_error(e)
        st.subheader('Saved training evaluation'); p=c.locate('model_evaluation.txt','models')
        if p:
            text=p.read_text(encoding='utf-8',errors='replace'); st.code(text,language='text'); st.download_button('Download evaluation',text,'model_evaluation.txt','text/plain'); st.caption('Saved training output; may be stale if the model was replaced. No new holdout performance is inferred from the dashboard dataset.')
        else: st.info('No saved evaluation file. Preserve the training evaluation produced by your existing train_model.py.')

def assessment():
    heading('03 / Screening','Assess a location','Enter observed readings to estimate whether closer inspection is warranted.')
    with st.form('risk_form'):
        loc=st.text_input('Location',placeholder='e.g. North campus library'); v=measurements('risk'); submitted=st.form_submit_button('Run assessment',type='primary')
    if submitted:
        try:
            r=c.assess(loc,v); history().append(r); st.session_state.pop('integrated_report',None)
            if c.enabled('enable_database'):
                try: c.save_risk(r); st.success('Assessment saved to cloud.')
                except Exception as e: remote_error(e)
            else: st.caption('Saved to this browser session. Cloud storage is disabled.')
        except Exception as e: local_error(e)
    r=latest()
    if not r: return
    st.divider(); st.subheader('Latest successful assessment'); st.caption(r['location']+' · '+r['created_at'])
    a,b=st.columns(2); a.metric('Review priority',r['risk_level']); b.metric('Higher-risk model score',f"{r['risk_score']:.2f}%")
    if r['risk_class']: st.warning('Higher review priority — verify measurements and arrange qualified inspection.')
    else: st.success('Lower review priority — continue routine monitoring.')
    fig=go.Figure(go.Bar(x=[r['risk_score']],y=['Model score'],orientation='h',marker_color=RED if r['risk_class'] else GREEN,text=[f"{r['risk_score']:.1f}%"],textposition='auto')); fig.update_xaxes(range=[0,100],title='Higher-risk score (%)'); chart(fig,'risk_score',155)
    left,right=st.columns([1,1])
    with left: st.subheader('Observed readings'); st.dataframe(readings(r),hide_index=True,use_container_width=True)
    with right:
        st.subheader('Suggested follow-up')
        for item in r['recommendations']: st.write('– '+item)
    export(pd.DataFrame([r]),'assessment.csv','risk_export')
    st.caption('Open Anomaly monitoring, Model explainability or Reports to analyze these same readings. Synthetic-data screening is not a leakage diagnosis.')

def anomaly():
    heading('04 / Diagnostics','Unusual observations','Identify measurements that depart from the Isolation Forest baseline.')
    one,batch,method=st.tabs(['Individual reading','Dataset analysis','Method'])
    with one:
        use=select_input('anomaly')
        with st.form('anomaly_form'):
            if use and latest(): loc=latest()['location']; v={k:latest()[k] for k in c.FEATURES}; st.dataframe(readings(v),hide_index=True)
            else: loc=st.text_input('Location',key='anomaly_loc'); v=measurements('anomaly')
            submit=st.form_submit_button('Analyze reading',type='primary')
        if submit:
            st.session_state.pop('studio_anomaly',None)
            try:
                row=c.anomalies(v).iloc[0]; record=row.to_dict(); record.update(location=loc or 'Unnamed location',created_at=datetime.now(timezone.utc).isoformat(),reasons=c.inspection_indicators(v)); st.session_state['studio_anomaly']=record
                if c.enabled('enable_database'):
                    try: c.save_anomaly(loc,row); st.success('Cloud record saved.')
                    except Exception as e: remote_error(e)
            except Exception as e: local_error(e)
        r=st.session_state.get('studio_anomaly')
        if r:
            a,b,d=st.columns(3); a.metric('Pattern',r['anomaly_status']); b.metric('Decision score',f"{r['anomaly_score']:.4f}"); d.metric('Model label',int(r['anomaly_prediction'])); st.caption(r.get('location','Latest reading'))
            (st.warning if r['anomaly_prediction']==-1 else st.success)('Unusual pattern — investigate further.' if r['anomaly_prediction']==-1 else 'Typical pattern relative to training baseline.')
            st.dataframe(readings(r),hide_index=True); st.subheader('Inspection indicators')
            for reason in r.get('reasons',c.inspection_indicators(r)): st.write('– '+reason)
            export(pd.DataFrame([r]),'anomaly_reading.csv','anomaly_one_export')
    with batch:
        upload=st.file_uploader('Upload readings CSV',type='csv',key='anomaly_csv'); st.caption('Without an upload, the synthetic dataset is used. Invalid rows are excluded and counted.')
        st.download_button('Download CSV template',pd.DataFrame([dict(zip(c.FEATURES,[3,650,4,12,3,45]))]).to_csv(index=False),'readings_template.csv','text/csv')
        if st.button('Analyze dataset',key='batch_run'):
            st.session_state.pop('studio_batch',None)
            try:
                raw=pd.read_csv(upload) if upload is not None else c.dataset()
                if len(raw)>20000: raise ValueError('Upload at most 20,000 records per analysis.')
                clean,rejected=c.valid_rows(raw)
                if clean.empty: raise ValueError('No valid measurements in dataset.')
                st.session_state['studio_batch']=(c.anomalies(clean),rejected)
            except Exception as e: local_error(e)
        saved=st.session_state.get('studio_batch')
        if saved is not None:
            df,rejected=saved; n=int((df.anomaly_prediction==-1).sum()); a,b,d,e=st.columns(4); a.metric('Analyzed',len(df)); b.metric('Unusual',n); d.metric('Typical',len(df)-n); e.metric('Excluded',rejected); st.caption(f'Flagged rate: {n/len(df):.1%}. Results correspond to the last submitted dataset.')
            left,right=st.columns(2)
            with left: counts=df.anomaly_status.value_counts().rename_axis('Status').reset_index(name='Records'); chart(px.pie(counts,names='Status',values='Records',hole=.65,color='Status',color_discrete_map=PALETTE),'batch_pie')
            with right: fig=px.histogram(df,x='anomaly_score',color_discrete_sequence=[GREEN]); fig.add_vline(x=0,line_dash='dash'); chart(fig,'batch_hist')
            chart(px.scatter(df,x='daily_usage_liters',y='night_flow_liters',color='anomaly_status',color_discrete_map=PALETTE,labels=NAMES),'batch_scatter'); flagged=st.checkbox('Show unusual readings only',value=True); out=df[df.anomaly_prediction==-1] if flagged else df; st.dataframe(out,hide_index=True); export(out,'anomaly_results.csv','batch_export')
    with method: st.write('Isolation Forest isolates observations through random tree splits. The decision score is negative for unusual observations and nonnegative for typical observations. It is not a probability or proof of leakage. Batch analysis stays local to the session.')

def shap_figure(ex,kind):
    import matplotlib.pyplot as plt
    import shap
    try:
        plt.figure()
        if kind=='waterfall': shap.plots.waterfall(ex,max_display=6,show=False)
        else: shap.plots.beeswarm(ex,max_display=6,show=False)
        fig=plt.gcf(); st.pyplot(fig,clear_figure=True)
    except Exception as e: st.warning(f'{kind.title()} plot could not render: {type(e).__name__}: {e}. Interactive SHAP values remain available.')
    finally: plt.close(plt.gcf())

def explainability():
    heading('05 / Model interpretation','Behind the prediction','Inspect local and global SHAP values, with explicit verification that contributions reconstruct the model score.')
    one,global_tab,method=st.tabs(['Individual explanation','Global patterns','How to interpret'])
    with one:
        use=select_input('shap')
        with st.form('shap_form'):
            if use and latest(): v={k:latest()[k] for k in c.FEATURES}; st.dataframe(readings(v),hide_index=True)
            else: v=measurements('shap')
            submit=st.form_submit_button('Explain prediction',type='primary')
        if submit:
            st.session_state.pop('studio_shap',None)
            try:
                with st.spinner('Calculating class-1 SHAP values'): ex,p=c.explain(v); st.session_state['studio_shap']=(ex,p)
            except Exception as e: local_error(e)
        r=st.session_state.get('studio_shap')
        if r:
            ex,p=r; delta=float(ex.values[0].sum()*100); a,b,d=st.columns(3); a.metric('Baseline',f'{ex.base_values[0]:.2%}'); b.metric('Net contribution',f'{delta:+.2f} pp'); d.metric('Explained score',f'{p[0]:.2%}'); st.success('SHAP additivity verified: baseline + contributions = model score.')
            df=pd.DataFrame({'Feature':ex.feature_names,'Input':ex.data[0],'Impact (pp)':ex.values[0]*100}); df['Direction']=np.where(df['Impact (pp)']>0,'Increases score',np.where(df['Impact (pp)']<0,'Decreases score','No contribution'))
            st.subheader('Waterfall explanation'); shap_figure(ex[0],'waterfall'); st.subheader('Interactive contributions'); fig=px.bar(df.sort_values('Impact (pp)'),x='Impact (pp)',y='Feature',color='Direction',orientation='h',color_discrete_map={'Increases score':RED,'Decreases score':BLUE,'No contribution':GREY},hover_data=['Input']); fig.add_vline(x=0,line_color=GREY); chart(fig,'shap_local',360)
            st.dataframe(df.round(4),hide_index=True); export(df,'shap.csv','shap_export'); st.subheader('Most influential factors')
            for _,row in df.assign(absimpact=df['Impact (pp)'].abs()).sort_values('absimpact',ascending=False).head(3).iterrows(): st.write(f"**{row['Feature']}** — {row['Impact (pp)']:+.2f} percentage points relative to baseline.")
    with global_tab:
        n=st.select_slider('Sample size',[25,50,100,200,500],value=100)
        if st.button('Run global analysis'):
            st.session_state.pop('studio_global',None)
            try:
                clean,rejected=c.valid_rows(c.dataset())
                if clean.empty: raise ValueError('No valid dataset observations.')
                with st.spinner('Calculating global SHAP values'): ex,p=c.explain(clean.sample(min(n,len(clean)),random_state=42)); st.session_state['studio_global']=(ex,p,rejected)
            except Exception as e: local_error(e)
        r=st.session_state.get('studio_global')
        if r:
            ex,p,rejected=r; a,b,d=st.columns(3); a.metric('Sampled observations',len(p)); b.metric('Features',len(ex.feature_names)); d.metric('Invalid rows excluded',rejected)
            imp=pd.DataFrame({'Feature':ex.feature_names,'Mean absolute impact (pp)':np.abs(ex.values).mean(axis=0)*100}); st.subheader('Global feature importance'); chart(px.bar(imp.sort_values('Mean absolute impact (pp)'),x='Mean absolute impact (pp)',y='Feature',orientation='h',color_discrete_sequence=[GREEN]),'shap_global'); st.dataframe(imp.sort_values('Mean absolute impact (pp)',ascending=False).round(4),hide_index=True); export(imp,'global_shap.csv','shap_global_export')
            st.subheader('Beeswarm summary'); shap_figure(ex,'beeswarm'); st.subheader('Feature dependence'); f=st.selectbox('Dependence feature',ex.feature_names); i=ex.feature_names.index(f); dep=pd.DataFrame({'Reading':ex.data[:,i],'Impact (pp)':ex.values[:,i]*100,'Model score (%)':p*100}); fig=px.scatter(dep,x='Reading',y='Impact (pp)',color='Model score (%)',color_continuous_scale=[BLUE,PAPER,RED],labels={'Reading':f}); fig.add_hline(y=0,line_dash='dash'); chart(fig,'shap_dependence')
    with method:
        st.latex(r'f(x)=E[f(X)]+\sum_i \phi_i'); st.write('Positive values increase the higher-risk model score; negative values reduce it. The baseline depends on the fitted trees. Global importance uses mean absolute SHAP contribution. These explanations do not establish physical causation.')

def records(cloud=False):
    heading('06 / Records','Cloud records' if cloud else 'Assessment journal','Review saved observations, compare locations and export the records you need.')
    if cloud and not c.enabled('enable_database'): st.info('Cloud storage is disabled in this deployment. Enable it only in trusted local development.'); return
    try:
        if cloud:
            table=st.radio('Record type',['risk_assessments','anomaly_records'],format_func=lambda x:x.replace('_',' ').title(),horizontal=True); st.button('Refresh cloud records'); df=c.fetch(table); st.caption('Up to 1,000 recent records.')
        else: df=pd.DataFrame(history())
    except Exception as e: remote_error(e); return
    if df.empty: st.info('No saved records.'); return
    if 'location' in df:
        loc=st.multiselect('Location',sorted(df.location.dropna().astype(str).unique()));
        if loc: df=df[df.location.isin(loc)]
    if 'risk_class' in df:
        df=standardized(df); chosen=st.multiselect('Review priority',list(df.priority.unique()));
        if chosen: df=df[df.priority.isin(chosen)]
        if df.empty: st.info('No matching records.'); return
        metrics(df); left,right=st.columns(2)
        with left:
            counts=df.priority.value_counts().rename_axis('Priority').reset_index(name='Records'); chart(px.pie(counts,names='Priority',values='Records',hole=.7,color='Priority',color_discrete_map=PALETTE),'records_pie')
        with right:
            if 'location' in df and df.risk_score.notna().any(): chart(px.bar(df.groupby('location',as_index=False).risk_score.mean(),x='location',y='risk_score',color_discrete_sequence=[GREEN],labels={'risk_score':'Mean score (%)'}),'records_location')
        if 'created_at' in df and df.risk_score.notna().any():
            trend=df.assign(time=pd.to_datetime(df.created_at,utc=True,errors='coerce')).dropna(subset=['time','risk_score']).sort_values('time'); chart(px.line(trend,x='time',y='risk_score',color='location' if 'location' in trend else None,markers=True,labels={'risk_score':'Model score (%)'}),'records_trend')
        display_records(df,'records')
    elif 'anomaly_prediction' in df:
        n=int((df.anomaly_prediction==-1).sum()); a,b,d=st.columns(3); a.metric('Loaded records',len(df)); b.metric('Unusual observations',n); d.metric('Flagged rate',f'{n/len(df):.1%}' if len(df) else '—'); chart(px.histogram(df,x='anomaly_score',color_discrete_sequence=[GREEN]),'cloud_anomaly'); flagged=st.checkbox('Flagged only'); out=df[df.anomaly_prediction==-1] if flagged else df; st.dataframe(out,hide_index=True,use_container_width=True); export(out,'anomaly_records.csv','records_export')

def assistant_context():
    ctx={}
    if latest(): ctx['risk']={k:v for k,v in latest().items() if k not in ('location','created_at')}
    if st.session_state.get('studio_anomaly'): ctx['anomaly']={k:v for k,v in st.session_state['studio_anomaly'].items() if k not in ('location','created_at')}
    if st.session_state.get('studio_shap'):
        ex,p=st.session_state['studio_shap']; ctx['shap']={'features':ex.feature_names,'readings':ex.data[0].tolist(),'contributions_pp':(ex.values[0]*100).tolist(),'score':float(p[0])}
    if ctx: ctx['note']='Independent latest assessments; compare readings before combining them.'
    return ctx

def assistant():
    heading('07 / Guidance','Water intelligence assistant','Discuss conservation, screening results and model interpretation with Gemini or local guidance.')
    ready=c.gemini_ready(); configured=str(c.config('gemini').get('model',''))
    if ready: st.success('Gemini credentials detected. Use the connection test to verify access.')
    elif not c.enabled('enable_gemini'): st.info('Gemini is disabled by [deployment]. Local guidance is available.')
    else: st.warning('Gemini is enabled but its API key is missing or still a placeholder.')
    with st.expander('AI configuration & connection',expanded=True):
        live=st.checkbox('Use Gemini API',value=ready,disabled=not ready,key='integrated_live'); include=st.checkbox('Include latest ML assessment results',value=False,key='integrated_context'); st.caption('Live mode sends the question, recent conversation and opted-in assessment context to Google. Do not enter private credentials or sensitive readings.')
        if ready:
            if st.button('List available Gemini models'):
                try: st.session_state['gemini_models']=c.available_gemini_models(); st.success('Model list retrieved.')
                except Exception as e: st.error(c.gemini_message(e))
            options=st.session_state.get('gemini_models',[])
            if options: name=st.selectbox('Text-generation model',options,index=options.index(configured) if configured in options else None,placeholder='Select a supported model')
            else: name=st.text_input('Configured model',value=configured,placeholder='Model ID from Google AI Studio')
            if st.button('Test Gemini connection',disabled=not bool(name)):
                try: answer=c.gemini_generate('Reply with a short confirmation that text generation works.',[],{},name); st.success('Live Gemini response received.'); st.write(answer)
                except Exception as e: st.error(c.gemini_message(e))
        else: name=configured
        ctx=assistant_context() if include else {}; st.caption('Context sources: '+(', '.join(k for k in ctx if k!='note') or 'none'))
    messages=st.session_state.setdefault('studio_chat',[])
    a,b,d=st.columns(3); a.metric('Requested mode','Gemini' if live else 'Local'); b.metric('Messages',len(messages)); d.metric('Context sources',len([k for k in ctx if k!='note']))
    if st.button('Clear conversation'): messages.clear(); st.rerun()
    def send(q):
        if not q.strip(): return
        notice=None
        if live and name:
            try:
                with st.spinner('Requesting Gemini'): answer=c.gemini_generate(q,messages,ctx,name)
                provider='Gemini · '+name
            except Exception as e: answer=c.fallback(q,ctx); provider='Local rule-based fallback'; notice=c.gemini_message(e)
        else: answer=c.fallback(q,ctx); provider='Local rule-based guidance'; notice='Select a verified model to use Gemini.' if live else None
        messages.extend([{'role':'user','content':q},{'role':'assistant','content':answer,'provider':provider,'notice':notice}]); st.rerun()
    if not messages:
        st.subheader('Suggested questions'); cols=st.columns(2)
        for i,q in enumerate(['How can I reduce water wastage?','Explain my latest risk assessment.','What does my anomaly result mean?','Explain my SHAP contributions.','What is night flow?','How does this project support SDG 6?']):
            if cols[i%2].button(q,key='suggest_'+str(i),use_container_width=True): send(q)
    for msg in messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['content']);
            if msg.get('provider'): st.caption(msg['provider'])
            if msg.get('notice'): st.warning(msg['notice'])
    q=st.chat_input('Ask about water management',max_chars=4000)
    if q: send(q)
    if messages: st.download_button('Export conversation',json.dumps(messages,ensure_ascii=False,indent=2),'conversation.json','application/json')

def reports():
    heading('08 / Reporting','Assessment reports','Create a portable summary of a selected observation and its supporting analysis.')
    records=list(history())
    if c.enabled('enable_database') and st.checkbox('Load recent cloud assessments'):
        try: records=c.fetch('risk_assessments').to_dict('records')
        except Exception as e: remote_error(e)
    if not records: st.info('Complete a risk assessment first.'); return
    i=st.selectbox('Assessment',range(len(records)),index=len(records)-1,format_func=lambda i:f"{records[i]['location']} · {records[i]['created_at']}"); r=records[i]; a,b=st.columns(2); a.metric('Review priority',r['risk_level']); score=r.get('risk_score'); b.metric('Model score',f'{score:.1f}%' if score is not None and pd.notna(score) else '—'); st.dataframe(readings(r),hide_index=True)
    include_a=st.checkbox('Include anomaly analysis',True); include_s=st.checkbox('Include SHAP analysis',True); guidance=st.text_area('Optional verified guidance for this assessment',max_chars=4000)
    identity=json.dumps(r,default=str,sort_keys=True)
    if st.button('Generate report',type='primary'):
        from .report import generate
        st.session_state.pop('integrated_report',None)
        try:
            with st.spinner('Preparing PDF'): data=generate(r,include_a,include_s,guidance)
            st.session_state['integrated_report']=(identity,include_a,include_s,guidance,data); st.success('Report generated. Review any unavailable analysis notices inside the PDF.')
        except Exception as e: local_error(e)
    result=st.session_state.get('integrated_report')
    if result and result[:4]==(identity,include_a,include_s,guidance): st.download_button('Download PDF',result[4],'JalRakshak_assessment.pdf','application/pdf',type='primary')

def diagnostics():
    heading('09 / System','System diagnostics','Verify local assets and services without exposing API credentials.')
    from importlib.metadata import version,PackageNotFoundError
    rows=[]
    for pkg in ['streamlit','pandas','numpy','scikit-learn','shap','plotly','matplotlib','reportlab','supabase','google-genai']:
        try: v=version(pkg)
        except PackageNotFoundError: v='Not installed'
        rows.append({'Package':pkg,'Version':v})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    assets=[('Dataset','demo_water_risk_dataset.csv','data'),('Risk model','water_risk_model.joblib','models'),('Anomaly model','anomaly_model.joblib','models')]
    st.dataframe(pd.DataFrame([{'Asset':label,'Status':'Found' if c.locate(name,folder) else 'Missing'} for label,name,folder in assets]),hide_index=True)
    if st.button('Run local smoke tests',type='primary'):
        v=dict(zip(c.FEATURES,[2,450,3,5,1,15]))
        for label,fn in [('Dataset',lambda: f'{len(c.dataset())} rows' if not c.dataset().empty else (_ for _ in ()).throw(ValueError('Dataset empty'))),('Random Forest',lambda: str(c.risk(v))),('Isolation Forest',lambda: str(c.anomalies(v).anomaly_status.iloc[0])),('SHAP',lambda: f'Additivity verified; score {c.explain(v)[1][0]:.2%}'),('PDF',lambda: str(len(__import__('workspace.report',fromlist=['generate']).generate(c.assess('Diagnostic',v),False,False)))+' bytes')]:
            try: st.success(label+': '+fn())
            except Exception as e: st.error(label+': '+type(e).__name__+': '+str(e))
    st.subheader('External services'); st.write('Supabase enabled: '+str(c.enabled('enable_database'))); st.write('Gemini credentials detected: '+str(c.gemini_ready()))
    if st.button('Test Supabase',disabled=not c.enabled('enable_database')):
        try:
            for table in ['risk_assessments','anomaly_records']: c.db().table(table).select('id').limit(1).execute()
            st.success('Both database tables are readable.')
        except Exception as e: remote_error(e)
    st.caption('For a live Gemini test, open AI assistant. Public demo must disable privileged database access and unrestricted Gemini requests.')

def about():
    heading('10 / Method','About JalRakshak','Academic water-waste screening and interpretation, aligned with SDG 6.')
    st.subheader('Why this project exists'); st.write('Unusual water use can go unnoticed when measurements are reviewed separately. This system combines six indicators to support review and human inspection.')
    st.subheader('Methodology'); st.table(pd.DataFrame([('Random Forest','Supervised binary review-priority classification'),('Isolation Forest','Unsupervised unusual-pattern detection'),('SHAP','Local and global feature contributions'),('Gemini','Optional contextual language guidance'),('Supabase','Persistent records in trusted environments'),('ReportLab','Portable PDF assessments')],columns=['Component','Purpose']))
    st.subheader('Limitations'); st.write('Training data is synthetic. No live sensors are connected. Model scores are not validated real-world leakage probabilities. Correlations, anomalies and SHAP contributions do not establish physical causation. Qualified inspection remains necessary.')
    st.subheader('Future work'); st.write('Collect verified field readings, evaluate real-world performance and false negatives, add authentication and row-level access control, and validate the system before piloting it.')
