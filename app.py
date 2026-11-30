from pathlib import Path
import math
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.model import TEAMS, load_model, load_training_data

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Boundary | IPL Score Intelligence", page_icon="🏏", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#080d18; --panel:#111a2b; --muted:#8b9bb4; --text:#f3f6fc; --lime:#c7f36b; --cyan:#53d6e8; }
.stApp { background: radial-gradient(ellipse at 82% 0%, rgba(39,94,112,.22), transparent 34%), radial-gradient(ellipse at 0% 30%, rgba(100,83,160,.12), transparent 35%), var(--bg); color:var(--text); font-family:'DM Sans',sans-serif; }
[data-testid="stHeader"] { background:rgba(8,13,24,.72); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#101a2b,#0b1220); border-right:1px solid rgba(255,255,255,.07); }
[data-testid="stSidebar"] * { color:#dce5f4; }
.block-container { padding-top:2.2rem; padding-bottom:3rem; max-width:1440px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
.hero { padding:28px 30px; border:1px solid rgba(255,255,255,.1); border-radius:24px; background:linear-gradient(115deg,rgba(28,47,69,.96),rgba(15,27,45,.8)); position:relative; overflow:hidden; animation:rise .7s ease both; }
.hero:after { content:'🏏'; position:absolute; right:38px; top:5px; font-size:100px; opacity:.12; transform:rotate(-18deg); }
.eyebrow { color:var(--lime); font-size:11px; font-weight:700; letter-spacing:.18em; text-transform:uppercase; }
.hero h1 { font-size:clamp(32px,4vw,54px); margin:8px 0 5px; color:#fff; }
.hero p { color:#aebbd0; margin:0; max-width:650px; }
.metric-card { background:linear-gradient(145deg,rgba(24,37,58,.96),rgba(15,24,40,.96)); border:1px solid rgba(255,255,255,.08); border-radius:18px; padding:19px 20px; min-height:112px; animation:rise .6s ease both; }
.metric-label { color:#93a4bd; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.08em; }
.metric-value { color:#fff; font-family:'Space Grotesk'; font-size:29px; font-weight:700; margin-top:7px; }
.metric-note { color:#a3b1c5; font-size:12px; margin-top:2px; }
.section-kicker { color:var(--lime); font-size:11px; letter-spacing:.16em; font-weight:700; text-transform:uppercase; margin-bottom:5px; }
.panel { background:rgba(17,26,43,.82); border:1px solid rgba(255,255,255,.08); border-radius:20px; padding:22px; }
.result { background:linear-gradient(120deg,rgba(199,243,107,.16),rgba(83,214,232,.08)); border:1px solid rgba(199,243,107,.35); border-radius:22px; padding:24px; animation:pop .55s cubic-bezier(.2,.8,.2,1) both; }
.result-number { font-family:'Space Grotesk'; font-size:clamp(42px,6vw,68px); line-height:1; font-weight:700; color:var(--lime); }
.stButton>button { background:linear-gradient(100deg,#c7f36b,#8fdc8b); color:#0c1720; border:0; border-radius:12px; font-weight:800; min-height:48px; transition:transform .2s,filter .2s; }
.stButton>button:hover { transform:translateY(-2px); filter:brightness(1.08); color:#0c1720; }
.stSelectbox label,.stNumberInput label,.stSlider label { color:#d8e2f1 !important; font-weight:600 !important; }
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input { background:#101b2d; border-color:#2a3b55; color:#fff; border-radius:10px; }
hr { border-color:rgba(255,255,255,.08); }
[data-testid="stDataFrame"] { border:1px solid rgba(255,255,255,.08); border-radius:12px; }
@keyframes rise { from{opacity:0;transform:translateY(14px)} to{opacity:1;transform:translateY(0)} }
@keyframes pop { 0%{opacity:0;transform:scale(.96)} 100%{opacity:1;transform:scale(1)} }
@media(max-width:700px){.hero{padding:22px}.hero:after{right:10px;font-size:65px}.block-container{padding-left:1rem;padding-right:1rem}.metric-value{font-size:24px}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_bundle():
    return load_model()

@st.cache_data
def get_data():
    return load_training_data()

with st.sidebar:
    st.markdown("<div style='font-family:Space Grotesk;font-size:25px;font-weight:700'>🏏 BOUNDARY<span style='color:#c7f36b'>.</span></div><div style='color:#8495ae;font-size:11px;letter-spacing:.15em;margin:2px 0 24px'>IPL SCORE INTELLIGENCE</div>", unsafe_allow_html=True)
    page = st.radio("WORKSPACE", ["Overview", "Predict score", "Match analytics", "About project"], label_visibility="visible")
    st.markdown("<div style='height:1px;background:#25334a;margin:22px 0'></div><div style='font-size:11px;color:#8394ac'>MODEL SNAPSHOT</div><div style='font-size:13px;margin-top:7px'>Historical IPL data · 2008–2020</div><div style='font-size:12px;color:#8b9bb4;margin-top:4px'>First-innings regression model</div>", unsafe_allow_html=True)

try:
    bundle = get_bundle()
    data = get_data()
except Exception as exc:
    st.error(str(exc))
    st.info("Install dependencies and train the model: `pip install -r requirements.txt` then `python train_model.py`.")
    st.stop()

model, metrics = bundle["model"], bundle["metrics"]

if page == "Overview":
    st.markdown("<div class='hero'><div class='eyebrow'>THE MATCH, IN NUMBERS</div><h1>Read the game.<br>Predict the finish.</h1><p>Explore historical IPL scoring patterns and estimate a first-innings total using live match conditions.</p></div>", unsafe_allow_html=True)
    st.write("")
    c1,c2,c3,c4 = st.columns(4)
    cards=[("BALL-BY-BALL ROWS",f"{metrics['rows_used']:,}","After project filters"),("TEAMS",str(data['bat_team'].nunique()),"Consistent team set"),("MAE",f"{metrics['mae']:.1f} runs","Test-set mean absolute error"),("MODEL R²",f"{metrics['r2']:.3f}","Test-set fit score")]
    for col,(label,value,note) in zip([c1,c2,c3,c4],cards):
        with col: st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",unsafe_allow_html=True)
    st.write("")
    left,right=st.columns([1.35,1])
    with left:
        st.markdown("<div class='section-kicker'>SCORING LANDSCAPE</div><h3>How IPL innings build</h3>",unsafe_allow_html=True)
        trend=data.groupby(pd.cut(data['overs'],bins=[5,10,15,20],right=False),observed=True)['runs'].mean().reset_index()
        trend['phase']=['Overs 5–9','Overs 10–14','Overs 15–19']
        fig=px.bar(trend,x='phase',y='runs',text_auto='.1f')
        fig.update_traces(marker_color='#c7f36b',marker_line_width=0,textposition='outside')
        fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=10,r=10,t=15,b=10),height=310,xaxis_title='',yaxis_title='Average runs at over snapshot',font_color='#c8d4e5')
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("<div class='section-kicker'>TOP RUN SCORING SIDES</div><h3>Team run averages</h3>",unsafe_allow_html=True)
        teams=data.groupby('bat_team')['total'].mean().sort_values().tail(8).reset_index()
        fig=px.bar(teams,x='total',y='bat_team',orientation='h',text_auto='.1f')
        fig.update_traces(marker_color='#53d6e8',textposition='outside')
        fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=5,r=35,t=15,b=5),height=310,xaxis_title='Average innings total',yaxis_title='',font_color='#c8d4e5')
        st.plotly_chart(fig,use_container_width=True)

elif page == "Predict score":
    st.markdown("<div class='section-kicker'>PREDICTION STUDIO</div><h1>Set the match situation</h1><p style='color:#93a4bd'>Enter the current innings state. The model estimates the final first-innings total.</p>",unsafe_allow_html=True)
    with st.form("prediction_form"):
        a,b=st.columns(2)
        with a:
            batting=st.selectbox("Batting team",TEAMS,index=4)
            runs=st.number_input("Current score (runs)",min_value=0,max_value=354,value=72,step=1)
            overs=st.number_input("Overs completed",min_value=5.0,max_value=19.5,value=10.0,step=0.1,help="Use cricket notation: 10.3 means 10 overs and 3 balls.")
        with b:
            bowling=st.selectbox("Bowling team",TEAMS,index=0)
            wickets=st.slider("Wickets fallen",0,9,2)
            runs5=st.number_input("Runs in last 5 overs",min_value=0,max_value=354,value=42,step=1)
            wickets5=st.number_input("Wickets in last 5 overs",min_value=0,max_value=9,value=1,step=1)
        submitted=st.form_submit_button("⚡  Predict innings total",use_container_width=True)
    if submitted:
        balls=int(round((overs-math.floor(overs))*10))
        errors=[]
        if batting==bowling: errors.append("Choose different batting and bowling teams.")
        if balls>5: errors.append("Overs must use valid ball notation (for example, 10.5 is the final ball of the 10th over).")
        if runs5>runs: errors.append("Last-five-over runs cannot exceed the current score.")
        if wickets5>wickets: errors.append("Last-five-over wickets cannot exceed total wickets fallen.")
        if errors:
            for e in errors: st.error(e)
        else:
            row=pd.DataFrame([{"bat_team":batting,"bowl_team":bowling,"runs":runs,"wickets":wickets,"overs":overs,"runs_last_5":runs5,"wickets_last_5":wickets5}])
            estimate=max(runs,int(round(model.predict(row)[0])))
            low=max(runs,estimate-7); high=estimate+7
            st.markdown(f"<div class='result'><div class='eyebrow'>MODEL ESTIMATE · FIRST INNINGS</div><div class='result-number'>{estimate}</div><div style='color:#d8e5d5;font-size:15px;margin-top:8px'>Likely score band: <b>{low}–{high}</b> runs</div><div style='color:#9fb3a8;font-size:12px;margin-top:12px'>{batting} vs {bowling} · {overs} overs · {wickets} wickets</div></div>",unsafe_allow_html=True)
            rate=runs/overs if overs else 0
            projected=(runs/overs)*20 if overs else 0
            st.write("")
            x,y,z=st.columns(3)
            x.metric("Current run rate",f"{rate:.2f}")
            y.metric("Straight-line projection",f"{projected:.0f}")
            z.metric("Model adjustment",f"{estimate-projected:+.0f} runs")
            st.caption("The score band is an indicative ±7-run display range, not a calibrated prediction interval. Model estimates are based on historical 2008–2020 data.")

elif page == "Match analytics":
    st.markdown("<div class='section-kicker'>DATA EXPLORER</div><h1>Explore IPL patterns</h1><p style='color:#93a4bd'>Filter historical innings and compare team scoring outcomes.</p>",unsafe_allow_html=True)
    selected=st.multiselect("Filter batting teams",TEAMS,default=TEAMS)
    view=data[data.bat_team.isin(selected)]
    l,r=st.columns(2)
    with l:
        avg=view.groupby('bat_team',as_index=False)['total'].mean().sort_values('total',ascending=False)
        fig=px.bar(avg,x='bat_team',y='total',color='total',color_continuous_scale=['#24556a','#53d6e8','#c7f36b'],title='Average innings total by batting team')
        fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=380,xaxis_title='',yaxis_title='Runs',coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
    with r:
        fig=px.histogram(view,x='total',nbins=35,title='Distribution of innings totals')
        fig.update_traces(marker_color='#c7f36b')
        fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=380,xaxis_title='Total runs',yaxis_title='Innings count')
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Recent dataset rows")
    st.dataframe(view[['bat_team','bowl_team','runs','wickets','overs','runs_last_5','wickets_last_5','total']].tail(20),use_container_width=True,hide_index=True)

else:
    st.markdown("<div class='section-kicker'>PROJECT NOTES</div><h1>About Boundary</h1>",unsafe_allow_html=True)
    st.markdown("""
    <div class='panel'>
    <h3>IPL first-innings score prediction</h3>
    <p style='color:#aebbd0'>This project uses ball-by-ball IPL records from 2008–2020 to estimate a first-innings total from the current match state.</p>
    <p><b>Inputs</b> · Batting team, bowling team, current runs, wickets, overs, runs in the last five overs and wickets in the last five overs.</p>
    <p><b>Model</b> · Random Forest regression with one-hot encoded team names.</p>
    <p><b>Preparation</b> · Retains the eight consistent teams used in the original notebook and removes snapshots before five overs.</p>
    <p><b>Limitations</b> · The dataset ends in 2020 and does not include current squads, player form, pitch conditions, toss context or modern rule changes. Treat estimates as educational, not betting or match guarantees.</p>
    </div>
    """,unsafe_allow_html=True)
    st.write("")
    st.json(metrics)

st.markdown("<div style='text-align:center;color:#64748b;font-size:11px;margin-top:44px'>BOUNDARY · IPL SCORE INTELLIGENCE · HISTORICAL DATA 2008–2020</div>",unsafe_allow_html=True)
