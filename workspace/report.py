from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from matplotlib.figure import Figure
import numpy as np
from . import core as c

def generate(r,include_a=True,include_s=True,guidance=''):
    buffer=BytesIO(); styles=getSampleStyleSheet(); story=[]; keep=[]
    def p(text,style='BodyText'): story.append(Paragraph(escape(str(text)),styles[style])); story.append(Spacer(1,7))
    def table(rows):
        t=Table([[Paragraph(escape(str(v)),styles['BodyText']) for v in row] for row in rows],colWidths=[230,220],repeatRows=1); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#DCE8DE')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F1F2EC')]),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7)])); story.append(t); story.append(Spacer(1,12))
    p('JalRakshak AI','Title'); p('Water risk assessment / '+r['location'],'Heading2'); p(r['created_at']); p(r['risk_level']+f" | Higher-risk model score: {r['risk_score']:.2f}%" if r.get('risk_score') is not None else r['risk_level']+' | Model score unavailable')
    table([['Indicator','Reading']]+[[label,f'{r[k]} {unit}'] for k,label,unit in zip(c.FEATURES,c.LABELS,c.UNITS)])
    v={k:r[k] for k in c.FEATURES}
    if include_a:
        p('Anomaly analysis','Heading2')
        try:
            row=c.anomalies(v).iloc[0]; p(f'{row.anomaly_status} | Decision score: {row.anomaly_score:.4f}. Recomputed using the current model.')
        except Exception as e: p('Anomaly analysis unavailable: '+type(e).__name__+'. Check System diagnostics.')
    if include_s:
        p('Model explanation','Heading2')
        try:
            ex,probs=c.explain(v)
            if abs(probs[0]*100-r['risk_score'])>.02 or c.risk(v)[0]!=r['risk_class']: raise ValueError('Stored prediction differs from current model')
            vals=ex.values[0]*100; p(f'Baseline: {ex.base_values[0]:.2%} | Explained score: {probs[0]:.2%}')
            fig=Figure(figsize=(7,3)); ax=fig.subplots(); ax.barh(ex.feature_names,vals,color=['#A94D3E' if v>0 else '#426F91' for v in vals]); ax.axvline(0,color='#666666'); ax.set_xlabel('Contribution (percentage points)'); fig.tight_layout(); img=BytesIO(); fig.savefig(img,format='png',dpi=140); img.seek(0); keep.append(img); story.append(Image(img,width=450,height=193)); table([['Feature','Contribution (pp)']]+[[n,f'{x:+.3f}'] for n,x in zip(ex.feature_names,vals)])
        except Exception as e: p('SHAP unavailable or current model does not match the stored assessment ('+type(e).__name__+'). Check System diagnostics.')
    p('Suggested follow-up','Heading2')
    for item in r['recommendations']: p(item)
    if guidance: p('Additional guidance supplied by user','Heading2'); p(guidance)
    p('Limitations','Heading2'); p('Synthetic training data; screening only. Anomaly and SHAP results do not establish physical leakage or causation. Qualified inspection required.')
    def footer(canvas,doc): canvas.setFont('Helvetica',8); canvas.setFillColor(colors.HexColor('#346B5C')); canvas.drawString(42,28,'JalRakshak / Academic prototype'); canvas.drawRightString(A4[0]-42,28,str(doc.page))
    SimpleDocTemplate(buffer,pagesize=A4,leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=45).build(story,onFirstPage=footer,onLaterPages=footer); return buffer.getvalue()
