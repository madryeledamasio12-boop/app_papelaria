import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from io import BytesIO
from datetime import datetime

st.set_page_config(
    page_title="MD Papelaria Criativa – Previsor de Demandas",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS apenas para elementos que NÃO ficam junto de st.metric/st.columns
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Nunito', sans-serif; }
.main .block-container { background-color: #FFF8F0; padding: 1.5rem 2rem; }
.header-box {
    background: linear-gradient(135deg,#FF8FB1 0%,#FF69B4 60%,#E6D5F7 100%);
    border-radius:16px; padding:2rem 2.5rem; margin-bottom:1.5rem;
    box-shadow:0 4px 20px rgba(255,105,180,.25);
}
.header-box h1{color:#fff!important;font-size:2.2rem;font-weight:800;margin:0 0 .2rem;text-shadow:0 1px 3px rgba(0,0,0,.15)}
.header-box h2{color:#FFF0F8!important;font-size:1.3rem;font-weight:600;margin:0 0 .3rem}
.header-box p {color:#FFE4F2!important;font-size:.95rem;margin:0}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#FFF0F8 0%,#F8E8FF 100%)}
input,textarea,select{background-color:#fff!important;color:#333!important}
</style>
""", unsafe_allow_html=True)

# ── FUNÇÕES ──────────────────────────────────

def gerar_previsoes_futuras(demandas, horizonte, metodo, janela=3, pesos=None, alfa=0.3):
    previsoes, hist = [], list(demandas)
    for _ in range(horizonte):
        if metodo == "ingenuo":
            p = float(hist[-1])
        elif metodo == "mms":
            p = float(np.mean(hist[-janela:])) if len(hist) >= janela else float(hist[-1])
        elif metodo == "mmp":
            n = len(pesos)
            p = float(np.dot(hist[-n:], pesos) / sum(pesos)) if len(hist) >= n else float(hist[-1])
        elif metodo == "ses":
            F = hist[0]
            for d in hist[1:]: F = alfa*d + (1-alfa)*F
            p = float(F)
        elif metodo == "rl":
            X = np.arange(1, len(hist)+1).reshape(-1,1)
            m = LinearRegression().fit(X, np.array(hist))
            p = float(m.predict([[len(hist)+1]])[0])
        else:
            p = float(hist[-1])
        previsoes.append(p); hist.append(p)
    return previsoes

def calcular_fitted(demandas, metodo, janela=3, pesos=None, alfa=0.3):
    reais, fitted = [], []
    if metodo == "ingenuo":
        for i in range(1, len(demandas)):
            fitted.append(demandas[i-1]); reais.append(demandas[i])
    elif metodo == "mms":
        for i in range(janela, len(demandas)):
            fitted.append(float(np.mean(demandas[i-janela:i]))); reais.append(demandas[i])
    elif metodo == "mmp":
        n = len(pesos)
        for i in range(n, len(demandas)):
            fitted.append(float(np.dot(demandas[i-n:i], pesos)/sum(pesos))); reais.append(demandas[i])
    elif metodo == "ses":
        F = demandas[0]
        for i in range(1, len(demandas)):
            fitted.append(F); reais.append(demandas[i])
            F = alfa*demandas[i] + (1-alfa)*F
    elif metodo == "rl":
        X = np.arange(1, len(demandas)+1).reshape(-1,1)
        m = LinearRegression().fit(X, np.array(demandas))
        fitted = list(m.predict(X)); reais = list(demandas)
    return reais, fitted

def calcular_erros(reais, previstos):
    r, p = np.array(reais, float), np.array(previstos, float)
    mae  = float(np.mean(np.abs(r-p)))
    rmse = float(np.sqrt(np.mean((r-p)**2)))
    with np.errstate(divide='ignore', invalid='ignore'):
        v = np.abs((r-p)/r)
        mape = float(np.mean(v)*100) if np.all(np.isfinite(v)) else None
    return mae, mape, rmse

def analisar_tendencia(demandas):
    X = np.arange(len(demandas)).reshape(-1,1)
    m = LinearRegression().fit(X, np.array(demandas))
    slope = m.coef_[0]
    cv = np.std(demandas)/np.mean(demandas)*100 if np.mean(demandas) else 0
    if cv > 20:    return "variavel",    slope, cv
    if slope > 2:  return "crescimento", slope, cv
    if slope < -2: return "queda",       slope, cv
    return "estavel", slope, cv

def gerar_pdf(produto, demandas, metodo_nome, mae, mape, rmse,
              prev_prox, est_seg, prod_rec, capacidade, tendencia,
              recomendacao, df_ranking):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.units import cm
        from reportlab.lib.enums import TA_CENTER
        buf = BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)
        PINK=colors.HexColor("#FF69B4"); PL=colors.HexColor("#FFB6C1")
        CREAM=colors.HexColor("#FFF8F0"); DARK=colors.HexColor("#333")
        sty = getSampleStyleSheet()
        def ps(name, base, **kw): return ParagraphStyle(name, parent=sty[base], **kw)
        T=ps("T","Title",  textColor=PINK,fontSize=20,spaceAfter=4,alignment=TA_CENTER)
        S=ps("S","Normal", textColor=DARK,fontSize=11,spaceAfter=2,alignment=TA_CENTER)
        H=ps("H","Heading2",textColor=PINK,fontSize=13,spaceBefore=12,spaceAfter=4)
        B=ps("B","Normal", textColor=DARK,fontSize=10,spaceAfter=4,leading=14)
        F=ps("F","Normal", fontSize=8,textColor=colors.grey,alignment=TA_CENTER)
        def mk_tbl(data, widths):
            t=Table(data,colWidths=widths)
            t.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),PINK),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[CREAM,colors.white]),
                ("GRID",(0,0),(-1,-1),.5,PL),("ALIGN",(0,0),(-1,-1),"CENTER"),("FONTSIZE",(0,0),(-1,-1),9),
            ])); return t
        now = datetime.now().strftime("%d/%m/%Y %H:%M")
        story=[
            Paragraph("🎀 MD Papelaria Criativa",T),
            Paragraph("📚 Previsor Inteligente de Demandas",S),
            Paragraph("Planejamento e Controle da Produção",S),
            HRFlowable(width="100%",thickness=2,color=PL,spaceAfter=10),
            Paragraph(f"<b>Produto:</b> {produto}",B),
            Paragraph(f"<b>Data:</b> {now}",B),
            Paragraph(f"<b>Método principal:</b> {metodo_nome}",B),Spacer(1,.3*cm),
            Paragraph("📊 Dados Históricos",H),
            mk_tbl([["Semana","Demanda"]]+[[str(i+1),str(int(d))] for i,d in enumerate(demandas)],[4*cm,4*cm]),
            Spacer(1,.3*cm),Paragraph("📉 Indicadores de Erro",H),
            mk_tbl([["Indicador","Valor"],
                    ["MAE",f"{mae:.2f}"],
                    ["MAPE",f"{mape:.2f}%" if mape else "–"],
                    ["RMSE",f"{rmse:.2f}"]],[9*cm,4*cm]),
            Spacer(1,.3*cm),Paragraph("📦 Resultados",H),
            Paragraph(f"<b>Próxima previsão:</b> {prev_prox:.0f} un.",B),
            Paragraph(f"<b>Estoque de segurança:</b> {est_seg:.0f} un. (1,65×σ)",B),
            Paragraph(f"<b>Produção recomendada:</b> {prod_rec:.0f} un.",B),
        ]
        if capacidade:
            story.append(Paragraph(f"<b>Capacidade:</b> {capacidade} un./semana",B))
        if df_ranking is not None and len(df_ranking):
            story+=[Spacer(1,.3*cm),Paragraph("🏆 Ranking de Métodos",H),
                mk_tbl([["#","Método","MAE","MAPE","RMSE"]]+
                    [[str(r.get("Posição",i+1)),r["Método"],
                      f"{r['MAE']:.2f}",f"{r['MAPE (%)']:.2f}%" if r["MAPE (%)"] else "–",f"{r['RMSE']:.2f}"]
                     for i,r in enumerate(df_ranking.to_dict("records"))],
                    [1.5*cm,6*cm,2.5*cm,2.5*cm,2.5*cm])]
        tlabels={"crescimento":"📈 Crescimento","queda":"📉 Queda",
                 "estavel":"➡ Estabilidade","variavel":"⚠ Alta Variabilidade"}
        story+=[Spacer(1,.3*cm),Paragraph("📊 Recomendação Gerencial",H),
                Paragraph(f"<b>Tendência:</b> {tlabels.get(tendencia,tendencia)}",B),
                Paragraph(recomendacao,B),Spacer(1,.3*cm),
                HRFlowable(width="100%",thickness=1,color=PL),
                Paragraph(f"Gerado em {now} | MD Papelaria Criativa",F)]
        doc.build(story); buf.seek(0); return buf.read()
    except Exception:
        return None

# ── SIDEBAR ──────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0'>
        <div style='font-size:2.5rem'>🎀</div>
        <div style='color:#FF69B4;font-weight:800;font-size:1.1rem'>MD Papelaria Criativa</div>
        <div style='color:#888;font-size:.8rem'>Previsor de Demandas</div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    produto = st.selectbox("📦 Produto", [
        "Caderno Universitário Personalizado","Planner Personalizado",
        "Bloco de Notas","Kit Papelaria","Etiquetas Escolares",
        "Caderno de Formatura","Produto Criativo Sob Encomenda",
    ])
    horizonte = st.selectbox("📅 Horizonte de Previsão (semanas)", [1,2,4,8,12], index=2)
    capacidade = st.number_input("🏭 Capacidade Produtiva (un./semana)", min_value=0, value=250, step=10)

    st.divider()
    METODOS_LABELS = [
        "🏆 Melhor automático (menor MAE)",
        "🔵 Método Ingênuo",
        "📊 Méd. Móvel 3 semanas",
        "📊 Méd. Móvel 4 semanas",
        "📊 Méd. Móvel 5 semanas",
        "⚖️ Méd. Ponderada",
        "📉 Suavização Exponencial",
        "📈 Regressão Linear",
    ]
    metodo_escolhido = st.selectbox("🔬 Método de Previsão", METODOS_LABELS,
        help="Define o método principal exibido no painel e relatório.")

    st.divider()
    alfa = st.slider("Alfa – Suavização Exponencial", 0.1, 0.9, 0.3, 0.05)
    pesos_str = st.text_input("Pesos – Méd. Ponderada (antigo→recente)", "0.2,0.3,0.5",
        help="Ex: 0.2,0.3,0.5 para 3 períodos")
    st.caption("v1.0 | Administração da Produção")

# ── HEADER ───────────────────────────────────

st.markdown("""
<div class="header-box">
  <h1>🎀 MD Papelaria Criativa</h1>
  <h2>📚 Previsor Inteligente de Demandas</h2>
  <p>Planejamento e Controle da Produção para Papelarias Personalizadas</p>
</div>""", unsafe_allow_html=True)

# ── ENTRADA DE DADOS ─────────────────────────

st.subheader("📥 Entrada de Dados Históricos")
tab_manual, tab_upload = st.tabs(["✍️ Digitação Manual", "📂 Upload CSV/XLSX"])

with tab_manual:
    st.write(f"**Produto selecionado:** {produto}")
    dados_str = st.text_area(
        "Demandas semanais separadas por vírgula (mínimo 8 semanas):",
        value="120,125,130,128,135,140,145,150,148,155,160,165", height=80)
    if st.button("✅ Processar dados digitados", type="primary"):
        try:
            vals = [float(x.strip()) for x in dados_str.split(",") if x.strip()]
            if any(v < 0 for v in vals):
                st.error("❌ Valores negativos não são permitidos.")
            elif len(vals) < 8:
                st.error(f"❌ Mínimo de 8 semanas. Você informou {len(vals)}.")
            else:
                st.session_state["demandas"] = vals
                st.success(f"✅ {len(vals)} semanas carregadas com sucesso!")
        except ValueError:
            st.error("❌ Dados inválidos. Use apenas números separados por vírgula.")

with tab_upload:
    arq = st.file_uploader("Arquivo CSV ou XLSX:", type=["csv","xlsx"])
    if arq:
        try:
            df_up = pd.read_csv(arq) if arq.name.endswith(".csv") else pd.read_excel(arq)
            col = next((c for c in df_up.columns if any(k in c.lower() for k in ["demanda","demand","venda"])),
                       df_up.columns[-1])
            vals = [float(v) for v in df_up[col].dropna()]
            if any(v < 0 for v in vals):
                st.error("❌ Arquivo contém valores negativos.")
            elif len(vals) < 8:
                st.error(f"❌ Mínimo de 8 semanas. Arquivo contém {len(vals)}.")
            else:
                st.session_state["demandas"] = vals
                st.success(f"✅ {len(vals)} semanas carregadas da coluna '{col}'!")
                st.dataframe(df_up.head())
        except Exception as e:
            st.error(f"❌ Erro ao ler arquivo: {e}")

if "demandas" not in st.session_state:
    st.info("ℹ️ **Digite ou envie os dados históricos acima** para iniciar a análise.")
    st.stop()

# ── PROCESSAMENTO ─────────────────────────────

demandas = st.session_state["demandas"]

try:
    pesos = [float(p.strip()) for p in pesos_str.split(",") if p.strip()]
    pesos = pesos if len(pesos) >= 2 else [0.2,0.3,0.5]
    pesos_norm = [p/sum(pesos) for p in pesos]
except Exception:
    pesos_norm = [0.2,0.3,0.5]

n = len(demandas)
semanas_hist = list(range(1, n+1))

prev_ingenuo = gerar_previsoes_futuras(demandas, horizonte, "ingenuo")
prev_mms3    = gerar_previsoes_futuras(demandas, horizonte, "mms", janela=3)
prev_mms4    = gerar_previsoes_futuras(demandas, horizonte, "mms", janela=4)
prev_mms5    = gerar_previsoes_futuras(demandas, horizonte, "mms", janela=5)
prev_mmp     = gerar_previsoes_futuras(demandas, horizonte, "mmp", pesos=pesos_norm)
prev_ses     = gerar_previsoes_futuras(demandas, horizonte, "ses", alfa=alfa)
X_rl = np.arange(1, n+1).reshape(-1,1)
m_rl = LinearRegression().fit(X_rl, np.array(demandas))
coef_rl, intercept_rl = m_rl.coef_[0], m_rl.intercept_
prev_rl = [float(m_rl.predict([[n+i]])[0]) for i in range(1, horizonte+1)]

prevs_todos = {
    "Método Ingênuo":       prev_ingenuo,
    "Méd. Móvel 3sem":      prev_mms3,
    "Méd. Móvel 4sem":      prev_mms4,
    "Méd. Móvel 5sem":      prev_mms5,
    "Méd. Ponderada":       prev_mmp,
    f"Suav. Exp. α={alfa}": prev_ses,
    "Regressão Linear":     prev_rl,
}

def get_erros(metodo, janela=3, pesos=None, alfa=0.3):
    r, f = calcular_fitted(demandas, metodo, janela=janela, pesos=pesos, alfa=alfa)
    return calcular_erros(r, f) if r and len(r) >= 2 else (None, None, None)

erros = {
    "Método Ingênuo":       get_erros("ingenuo"),
    "Méd. Móvel 3sem":      get_erros("mms", janela=3),
    "Méd. Móvel 4sem":      get_erros("mms", janela=4),
    "Méd. Móvel 5sem":      get_erros("mms", janela=5),
    "Méd. Ponderada":       get_erros("mmp", pesos=pesos_norm),
    f"Suav. Exp. α={alfa}": get_erros("ses", alfa=alfa),
    "Regressão Linear":     get_erros("rl"),
}
ranking = sorted(
    [{"Posição": 0, "Método": k, "MAE": mae, "MAPE (%)": mape, "RMSE": rmse,
      "Previsão (próx.)": prevs_todos[k][0]}
     for k, (mae, mape, rmse) in erros.items() if mae is not None],
    key=lambda x: x["MAE"]
)
for i, r in enumerate(ranking): r["Posição"] = i+1
df_ranking = pd.DataFrame(ranking)
melhor_metodo = ranking[0]["Método"] if ranking else "Regressão Linear"

SEL_MAP = {
    "🏆 Melhor automático (menor MAE)": None,
    "🔵 Método Ingênuo":               prev_ingenuo,
    "📊 Méd. Móvel 3 semanas":         prev_mms3,
    "📊 Méd. Móvel 4 semanas":         prev_mms4,
    "📊 Méd. Móvel 5 semanas":         prev_mms5,
    "⚖️ Méd. Ponderada":              prev_mmp,
    "📉 Suavização Exponencial":        prev_ses,
    "📈 Regressão Linear":             prev_rl,
}
sel_prev = SEL_MAP.get(metodo_escolhido)
if sel_prev is None:
    previsao_proxima = float(ranking[0]["Previsão (próx.)"] if ranking else prev_ses[0])
    metodo_usado = f"🏆 {melhor_metodo}"
else:
    previsao_proxima = float(sel_prev[0])
    metodo_usado = metodo_escolhido

tendencia, slope, cv = analisar_tendencia(demandas)
std_hist  = float(np.std(demandas))
est_seg   = 1.65 * std_hist
media_hist = float(np.mean(demandas))
ultima_demanda = demandas[-1]
prod_recomendada = previsao_proxima + est_seg
semanas_fut = list(range(n+1, n+horizonte+1))

recomendacoes = {
    "crescimento": (
        f"A demanda de {produto.lower()} apresenta tendência de crescimento "
        f"(+{slope:.1f} un./semana). Recomenda-se aumentar gradualmente a produção, "
        "revisar estoques de capas, espirais e folhas e avaliar ampliação da capacidade. "
        "Antecipe compras de matéria-prima para evitar atrasos em encomendas."
    ),
    "queda": (
        f"A demanda apresenta tendência de queda ({slope:.1f} un./semana). "
        "Recomenda-se cautela na produção para evitar excesso de estoque. "
        "Avalie promoções e reduza gradualmente a compra de matéria-prima."
    ),
    "estavel": (
        "A demanda apresenta comportamento estável, permitindo planejamento produtivo "
        "com menor risco. Mantenha os níveis atuais de produção e aproveite para "
        "negociar fornecimento de capas, espirais e folhas com preços competitivos."
    ),
    "variavel": (
        f"A demanda apresenta oscilações significativas (CV={cv:.1f}%). "
        "Analise sazonalidade, volta às aulas e campanhas promocionais. "
        "Mantenha estoque de segurança elevado e revise as previsões semanalmente."
    ),
}
recomendacao_txt = recomendacoes[tendencia]

if capacidade > 0:
    pct_cap = (previsao_proxima / capacidade) * 100
    if pct_cap <= 80:   cap_icon, cap_txt = "🟢", f"Capacidade suficiente – previsão representa {pct_cap:.0f}% da capacidade."
    elif pct_cap <= 95: cap_icon, cap_txt = "🟡", f"Capacidade próxima do limite – previsão representa {pct_cap:.0f}%. Atenção!"
    else:               cap_icon, cap_txt = "🔴", f"Capacidade insuficiente – previsão ({previsao_proxima:.0f}) supera {pct_cap:.0f}% da capacidade!"
else:
    cap_icon, cap_txt = None, None

# ── DASHBOARD (apenas st.metric e st.write – ZERO html inline) ──

st.subheader("📊 Dashboard Executivo")

col1, col2, col3 = st.columns(3)
col4, col5, col6 = st.columns(3)

with col1: st.metric("📦 Última Demanda",    f"{ultima_demanda:.0f} un.", help=f"Semana {n}")
with col2: st.metric("📊 Média Histórica",   f"{media_hist:.0f} un.",    help=f"Últimas {n} semanas")
with col3:
    delta = previsao_proxima - ultima_demanda
    st.metric("📈 Próxima Previsão", f"{previsao_proxima:.0f} un.",
              delta=f"{delta:+.0f}", help=f"Método: {metodo_usado}")
with col4: st.metric("🏆 Melhor Método",      melhor_metodo[:20], help="Por menor MAE")
with col5: st.metric("🛡️ Estoque Segurança",  f"{est_seg:.0f} un.",       help=f"1,65 × σ={std_hist:.1f}")
with col6: st.metric("🏭 Prod. Recomendada",  f"{prod_recomendada:.0f} un.", help="Previsão + Estoque Seg.")

st.divider()

# Tendência e capacidade como texto nativo
tend_icons = {"crescimento":"📈","queda":"📉","estavel":"➡️","variavel":"⚠️"}
tend_names = {"crescimento":"Crescimento","queda":"Queda","estavel":"Estabilidade","variavel":"Alta Variabilidade"}
tend_icon = tend_icons[tendencia]
tend_name = tend_names[tendencia]

info_cols = st.columns([2,2,1])
with info_cols[0]:
    st.write(f"**Tendência:** {tend_icon} {tend_name}  |  Inclinação: {slope:+.2f} un./sem  |  CV: {cv:.1f}%")
with info_cols[1]:
    st.write(f"**Método selecionado:** {metodo_usado}")
with info_cols[2]:
    if cap_icon:
        st.write(f"{cap_icon} {cap_txt}")

st.divider()

# ── GRÁFICOS ─────────────────────────────────

st.subheader("📈 Análise Gráfica")

CORES = ["#FF69B4","#FF8FB1","#9B59B6","#FFB6C1","#C2185B","#E6D5F7","#FF4081"]

# G1 – Histórico
fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=semanas_hist, y=demandas, mode="lines+markers",
    name="Histórico", line=dict(color="#FF69B4",width=2.5), marker=dict(size=7),
    fill="tozeroy", fillcolor="rgba(255,105,180,0.08)"))
fig1.update_layout(title="📦 Histórico de Vendas Semanais",
    xaxis_title="Semana", yaxis_title="Demanda (un.)",
    plot_bgcolor="#FFF8F0", paper_bgcolor="#FFFFFF", height=320,
    margin=dict(l=40,r=20,t=50,b=40))
st.plotly_chart(fig1, use_container_width=True)

# G2 – Histórico + todos os métodos
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=semanas_hist, y=demandas, mode="lines+markers",
    name="Histórico", line=dict(color="#333",width=2.5), marker=dict(size=7)))
for i, (nome, prev) in enumerate(prevs_todos.items()):
    x2 = [semanas_hist[-1]] + semanas_fut
    y2 = [demandas[-1]] + prev
    fig2.add_trace(go.Scatter(x=x2, y=y2, mode="lines+markers", name=nome,
        line=dict(color=CORES[i%len(CORES)], width=1.8, dash="dot"), marker=dict(size=5)))
fig2.add_vrect(x0=n+.5, x1=n+horizonte+.5, fillcolor="rgba(230,213,247,0.15)", layer="below", line_width=0)
fig2.update_layout(title="📊 Histórico + Previsões Futuras",
    xaxis_title="Semana", yaxis_title="Demanda (un.)",
    plot_bgcolor="#FFF8F0", paper_bgcolor="#FFFFFF", height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=40,r=20,t=80,b=40))
st.plotly_chart(fig2, use_container_width=True)

cg3, cg4 = st.columns(2)

with cg3:
    nomes = list(prevs_todos.keys())
    vals  = [v[0] for v in prevs_todos.values()]
    cores_bar = ["#d4edda" if nomes[i] == melhor_metodo else "#FFB6C1" for i in range(len(nomes))]
    fig3 = go.Figure(go.Bar(y=nomes, x=vals, orientation="h",
        marker_color=cores_bar, text=[f"{v:.0f}" for v in vals], textposition="outside"))
    fig3.update_layout(title="🏆 Previsão Próxima Semana – por Método",
        xaxis_title="Un.", plot_bgcolor="#FFF8F0", paper_bgcolor="#FFFFFF",
        height=350, margin=dict(l=10,r=60,t=50,b=40))
    st.plotly_chart(fig3, use_container_width=True)

with cg4:
    tl = [intercept_rl + coef_rl*x for x in range(1, n+1)]
    tf = [intercept_rl + coef_rl*x for x in range(n+1, n+horizonte+1)]
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=semanas_hist, y=demandas, mode="markers",
        name="Histórico", marker=dict(color="#FF8FB1",size=8)))
    fig4.add_trace(go.Scatter(x=semanas_hist, y=tl, mode="lines",
        name="Tendência", line=dict(color="#FF69B4",width=2)))
    fig4.add_trace(go.Scatter(x=semanas_fut, y=tf, mode="lines",
        name="Projeção", line=dict(color="#9B59B6",width=2,dash="dot")))
    fig4.update_layout(title="📈 Tendência da Demanda",
        xaxis_title="Semana", yaxis_title="Demanda (un.)",
        plot_bgcolor="#FFF8F0", paper_bgcolor="#FFFFFF",
        height=350, margin=dict(l=40,r=20,t=50,b=40))
    st.plotly_chart(fig4, use_container_width=True)

cg5, cg6 = st.columns(2)

with cg5:
    if capacidade > 0:
        sel_serie = SEL_MAP.get(metodo_escolhido) or (prev_ses if not ranking else
            prevs_todos.get(ranking[0]["Método"], prev_ses))
        fig5 = go.Figure()
        fig5.add_trace(go.Bar(x=semanas_fut, y=sel_serie[:horizonte],
            name="Demanda Prevista", marker_color="#FF8FB1"))
        fig5.add_hline(y=capacidade, line=dict(color="#28a745",width=2.5,dash="dash"),
            annotation_text=f"Capacidade: {capacidade}", annotation_position="top right")
        fig5.update_layout(title="🏭 Capacidade × Demanda Prevista",
            xaxis_title="Semana", yaxis_title="Un.",
            plot_bgcolor="#FFF8F0", paper_bgcolor="#FFFFFF",
            height=350, margin=dict(l=40,r=20,t=50,b=40))
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("Informe a capacidade produtiva na barra lateral para ver este gráfico.")

with cg6:
    fig6 = go.Figure()
    fig6.add_trace(go.Box(y=demandas, name="Histórico",
        marker_color="#FF8FB1", line_color="#FF69B4", boxmean=True))
    if horizonte > 1:
        fig6.add_trace(go.Box(y=prev_ses, name=f"Suav. Exp. ({horizonte}sem)",
            marker_color="#E6D5F7", line_color="#9B59B6", boxmean=True))
        fig6.add_trace(go.Box(y=prev_rl, name=f"Reg. Linear ({horizonte}sem)",
            marker_color="#FFB6C1", line_color="#C2185B", boxmean=True))
    fig6.update_layout(title="📦 Distribuição: Histórico × Futuro",
        yaxis_title="Demanda (un.)", plot_bgcolor="#FFF8F0", paper_bgcolor="#FFFFFF",
        height=350, margin=dict(l=40,r=20,t=50,b=40))
    st.plotly_chart(fig6, use_container_width=True)

# ── RANKING ──────────────────────────────────

st.subheader("🏆 Ranking de Métodos")
st.warning("⚠️ O menor erro histórico **não garante** a melhor previsão futura. Analise o contexto antes de decidir.")

if len(df_ranking):
    df_show = df_ranking[["Posição","Método","MAE","MAPE (%)","RMSE","Previsão (próx.)"]].copy()
    df_show["MAE"]              = df_show["MAE"].map(lambda x: f"{x:.2f}")
    df_show["MAPE (%)"]         = df_show["MAPE (%)"].map(lambda x: f"{x:.2f}%" if x else "–")
    df_show["RMSE"]             = df_show["RMSE"].map(lambda x: f"{x:.2f}")
    df_show["Previsão (próx.)"] = df_show["Previsão (próx.)"].map(lambda x: f"{x:.0f}")

    def hl(row):
        return ["background-color:#d4edda;font-weight:bold"]*len(row) if int(row["Posição"])==1 else [""]*len(row)

    st.dataframe(df_show.style.apply(hl, axis=1), use_container_width=True, hide_index=True)

# ── ESTOQUE DE SEGURANÇA ──────────────────────

st.subheader("🛡️ Estoque de Segurança e Produção")
es1, es2, es3 = st.columns(3)
with es1: st.metric("Desvio Padrão (σ)", f"{std_hist:.2f}")
with es2: st.metric("Estoque de Segurança", f"{est_seg:.0f} un.", help="1,65 × σ → nível de serviço 95%")
with es3: st.metric("Produção Recomendada", f"{prod_recomendada:.0f} un.", help="Previsão + Estoque Seg.")

st.info(
    f"📌 Previsão **{previsao_proxima:.0f} un.** + Estoque de segurança **{est_seg:.0f} un.** "
    f"= Produção recomendada **{prod_recomendada:.0f} un.** (95% nível de serviço)."
)

# ── RECOMENDAÇÃO GERENCIAL ────────────────────

st.subheader("📊 Recomendação Gerencial")
st.success(f"{tend_icon} **{tend_name}**\n\n{recomendacao_txt}")
if cap_icon:
    if cap_icon == "🟢":   st.success(f"{cap_icon} **Capacidade Produtiva:** {cap_txt}")
    elif cap_icon == "🟡": st.warning(f"{cap_icon} **Capacidade Produtiva:** {cap_txt}")
    else:                  st.error(  f"{cap_icon} **Capacidade Produtiva:** {cap_txt}")

# ── TABELA DE PREVISÕES ──────────────────────

st.subheader("📅 Tabela de Previsões Futuras")
df_prev = pd.DataFrame({"Semana": semanas_fut})
df_prev["Método Ingênuo"]        = [round(v,1) for v in prev_ingenuo]
df_prev["Méd. Móvel 3sem"]       = [round(v,1) for v in prev_mms3]
df_prev["Méd. Móvel 4sem"]       = [round(v,1) for v in prev_mms4]
df_prev["Méd. Móvel 5sem"]       = [round(v,1) for v in prev_mms5]
df_prev["Méd. Ponderada"]        = [round(v,1) for v in prev_mmp]
df_prev[f"Suav. Exp. α={alfa}"]  = [round(v,1) for v in prev_ses]
df_prev["Regressão Linear"]      = [round(v,1) for v in prev_rl]
st.dataframe(df_prev, use_container_width=True, hide_index=True)

# ── EXPORTAÇÃO ───────────────────────────────

st.subheader("💾 Exportação")
ce1, ce2 = st.columns(2)

with ce1:
    try:
        buf_xl = BytesIO()
        with pd.ExcelWriter(buf_xl, engine="openpyxl") as w:
            pd.DataFrame({"Semana": semanas_hist, "Demanda": demandas}).to_excel(w, "Histórico", index=False)
            df_prev.to_excel(w, "Previsões", index=False)
            if len(df_ranking): df_ranking.to_excel(w, "Ranking", index=False)
        buf_xl.seek(0)
        st.download_button("📊 Baixar Relatório Excel", buf_xl,
            file_name=f"md_papelaria_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary")
    except Exception as e:
        st.warning(f"Erro ao gerar Excel: {e}")

with ce2:
    try:
        mae_r  = ranking[0]["MAE"]      if ranking else 0
        mape_r = ranking[0]["MAPE (%)"] if ranking else 0
        rmse_r = ranking[0]["RMSE"]     if ranking else 0
        pdf = gerar_pdf(produto, demandas, metodo_usado, mae_r, mape_r, rmse_r,
                        previsao_proxima, est_seg, prod_recomendada, capacidade,
                        tendencia, recomendacao_txt, df_ranking)
        if pdf:
            st.download_button("📄 Baixar Relatório PDF", pdf,
                file_name=f"md_papelaria_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf", type="primary")
        else:
            st.warning("ReportLab não instalado. Execute: pip install reportlab")
    except Exception as e:
        st.warning(f"Erro ao gerar PDF: {e}")

# ── RODAPÉ ───────────────────────────────────

st.divider()
st.caption("🎀 MD Papelaria Criativa – Previsor Inteligente de Demandas  |  "
           "Planejamento e Controle da Produção  |  "
           "⚠️ Previsões são estimativas baseadas em dados históricos.")
