"""Interface Streamlit: comparação de dois modelos quadráticos (CCD × BBD) por Monte Carlo.

Execute com:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import anova
import models as mdl
import plots
import simulation as sim

st.set_page_config(page_title="CCD × BBD — Monte Carlo", layout="wide")

FATORES = sim.FATORES


# --------------------------------------------------------------------------- #
# Cache da simulação
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Simulando...")
def simulacao_cache(
    n: int,
    medias: tuple[float, ...],
    dps: tuple[float, ...],
    seed: int,
    truncar: bool,
    limites: tuple[float, float],
    coefs1: tuple[tuple[str, float], ...],
    coefs2: tuple[tuple[str, float], ...],
) -> pd.DataFrame:
    """Executa ``simulation.simular`` com cache (argumentos hasháveis)."""
    return sim.simular(n, medias, dps, seed, truncar, limites, dict(coefs1), dict(coefs2))


# --------------------------------------------------------------------------- #
# Estado inicial
# --------------------------------------------------------------------------- #
def restaurar_exemplos() -> None:
    """Restaura os coeficientes de exemplo e recria os editores."""
    st.session_state["coefs1_df"] = mdl.coefs_para_df(mdl.COEFS_PADRAO_CCD, 1)
    st.session_state["coefs2_df"] = mdl.coefs_para_df(mdl.COEFS_PADRAO_BBD, 2)
    st.session_state["versao"] = st.session_state.get("versao", 0) + 1


if "coefs1_df" not in st.session_state:
    restaurar_exemplos()


# --------------------------------------------------------------------------- #
# Barra lateral
# --------------------------------------------------------------------------- #
def editor_coefs(chave: str, titulo: str) -> dict[str, float]:
    """Mostra a tabela editável de coeficientes e devolve o dicionário de valores."""
    st.markdown(f"**{titulo}**")
    editado = st.data_editor(
        st.session_state[chave],
        key=f"editor_{chave}_{st.session_state['versao']}",
        hide_index=True,
        width="stretch",
        disabled=["termo", "descricao"],
        column_config={"valor": st.column_config.NumberColumn("valor", format="%.4f", required=True)},
    )
    try:
        return mdl.df_para_coefs(editado)
    except ValueError as exc:
        st.error(f"Coeficientes inválidos ({titulo}): {exc}")
        st.stop()


with st.sidebar:
    st.header("Coeficientes")
    arquivo = st.file_uploader("Importar CSV (termo, CCD, BBD)", type="csv")
    if arquivo is not None and st.session_state.get("ultimo_upload") != arquivo.file_id:
        st.session_state["ultimo_upload"] = arquivo.file_id
        try:
            c1, c2 = mdl.importar_csv(arquivo.getvalue())
            st.session_state["coefs1_df"] = mdl.coefs_para_df(c1, 1)
            st.session_state["coefs2_df"] = mdl.coefs_para_df(c2, 2)
            st.session_state["versao"] += 1
            st.success("Coeficientes importados.")
        except ValueError as exc:
            st.error(str(exc))

    coefs1 = editor_coefs("coefs1_df", "Modelo 1 — CCD (a)")
    coefs2 = editor_coefs("coefs2_df", "Modelo 2 — BBD (b)")

    col_a, col_b = st.columns(2)
    col_a.download_button(
        "Exportar CSV", mdl.exportar_csv(coefs1, coefs2), "coeficientes.csv", "text/csv",
        width="stretch",
    )
    col_b.button("Restaurar exemplos", on_click=restaurar_exemplos, width="stretch")

    st.divider()
    st.header("Unidades reais → codificadas")
    with st.expander("Centro e semi-amplitude de cada fator"):
        st.caption("x_cod = (x_real − centro) / semi-amplitude")
        centros, semis = [], []
        for f in FATORES:
            c1_, c2_ = st.columns(2)
            centros.append(c1_.number_input(f"Centro {f}", value=0.0, key=f"centro_{f}"))
            semis.append(c2_.number_input(f"Semi-amp. {f}", value=1.0, min_value=1e-9,
                                          format="%.4f", key=f"semi_{f}"))
    usar_reais = st.checkbox("Informar média e DP da simulação em unidades reais")

    st.divider()
    st.header("Simulação Monte Carlo")
    n_amostras = int(st.number_input("Número de amostras (N)", 100, 1_000_000, 10_000, step=1_000))
    seed = int(st.number_input("Semente aleatória (seed)", 0, 2**31 - 1, 42))

    medias: list[float] = []
    dps: list[float] = []
    for i, f in enumerate(FATORES):
        c1_, c2_ = st.columns(2)
        if usar_reais:
            mu_real = c1_.number_input(f"Média {f} (real)", value=float(centros[i]), key=f"mu_real_{f}")
            sd_real = c2_.number_input(f"DP {f} (real)", value=0.5 * semis[i], min_value=0.0,
                                       format="%.4f", key=f"sd_real_{f}")
            medias.append(float(mdl.real_para_codificado(mu_real, centros[i], semis[i])))
            dps.append(float(sd_real / semis[i]))
        else:
            medias.append(c1_.number_input(f"Média {f}", value=0.0, key=f"mu_{f}"))
            dps.append(c2_.number_input(f"DP {f}", value=0.5, min_value=0.0, format="%.4f", key=f"sd_{f}"))
    if usar_reais:
        st.caption("Em unidades codificadas: média = "
                   + ", ".join(f"{m:.3g}" for m in medias) + "; DP = " + ", ".join(f"{s:.3g}" for s in dps))

    truncar = st.checkbox("Truncar à região experimental", value=False)
    alfa = st.number_input("α (pontos axiais do CCD)", 1.0, 5.0, float(round(mdl.ALFA_CCD_ROTACIONAL, 3)),
                           step=0.001, format="%.3f")
    regiao = st.radio("Região experimental", ["[−1, 1]", "[−α, α]"], horizontal=True)
    limites = (-1.0, 1.0) if regiao == "[−1, 1]" else (-float(alfa), float(alfa))

# --------------------------------------------------------------------------- #
# Simulação (com cache)
# --------------------------------------------------------------------------- #
df = simulacao_cache(
    n_amostras, tuple(map(float, medias)), tuple(map(float, dps)), seed, truncar, limites,
    tuple(coefs1.items()), tuple(coefs2.items()),
)

st.title("Comparação de modelos quadráticos: CCD × BBD")
aba_coef, aba_sim, aba_sup, aba_dif, aba_anova = st.tabs(
    ["Coeficientes", "Simulação", "Superfícies", "Diferenças", "ANOVA"])

# --------------------------------------------------------------------------- #
# Aba 1 — Coeficientes
# --------------------------------------------------------------------------- #
with aba_coef:
    st.warning(
        "**Atenção:** os dois modelos precisam estar na **mesma escala de codificação**. "
        "No CCD os pontos axiais ficam em ±α; no BBD os níveis são −1, 0 e +1. "
        "Comparar modelos com codificações diferentes leva a conclusões incorretas."
    )
    st.latex(r"Y_1 = a_0 + a_1X_1 + a_2X_2 + a_3X_3 + a_{11}X_1^2 + a_{22}X_2^2 + a_{33}X_3^2"
             r" + a_{12}X_1X_2 + a_{13}X_1X_3 + a_{23}X_2X_3 \quad \text{(CCD)}")
    st.latex(r"Y_2 = b_0 + b_1X_1 + b_2X_2 + b_3X_3 + b_{11}X_1^2 + b_{22}X_2^2 + b_{33}X_3^2"
             r" + b_{12}X_1X_2 + b_{13}X_1X_3 + b_{23}X_2X_3 \quad \text{(BBD)}")
    comparacao = pd.DataFrame(
        {
            "Termo": [mdl.DESCRICAO[t] for t in mdl.TERMOS],
            "CCD (a)": [coefs1[t] for t in mdl.TERMOS],
            "BBD (b)": [coefs2[t] for t in mdl.TERMOS],
            "Diferença (a − b)": [coefs1[t] - coefs2[t] for t in mdl.TERMOS],
        }
    )
    st.dataframe(comparacao.style.format({c: "{:.4f}" for c in comparacao.columns[1:]}),
                 hide_index=True, width="stretch")

    st.subheader("Conversão de unidades reais ↔ codificadas")
    st.caption("Usa o centro e a semi-amplitude definidos na barra lateral.")
    for i, f in enumerate(FATORES):
        c1_, c2_ = st.columns(2)
        real = c1_.number_input(f"{f} real", value=float(centros[i]), key=f"conv_real_{f}")
        c1_.write(f"→ codificado: **{float(mdl.real_para_codificado(real, centros[i], semis[i])):.4f}**")
        cod = c2_.number_input(f"{f} codificado", value=0.0, key=f"conv_cod_{f}")
        c2_.write(f"→ real: **{float(mdl.codificado_para_real(cod, centros[i], semis[i])):.4f}**")

# --------------------------------------------------------------------------- #
# Aba 2 — Simulação
# --------------------------------------------------------------------------- #
with aba_sim:
    st.subheader("Estatísticas descritivas")
    if np.all(df["D"] == 0):
        st.info("Os dois modelos são idênticos: D = 0 para todas as amostras.")
    st.dataframe(sim.estatisticas_descritivas(df).style.format("{:.4f}"), width="stretch")

    media_d, ic_inf, ic_sup = sim.ic_media(df["D"].to_numpy())
    teste = sim.teste_t_pareado(df["Y1"].to_numpy(), df["Y2"].to_numpy())
    st.subheader("Média de D = Y1 − Y2")
    c1_, c2_, c3_, c4_ = st.columns(4)
    c1_.metric("Média de D", f"{media_d:.4f}")
    c2_.metric("IC 95% (inferior)", f"{ic_inf:.4f}")
    c3_.metric("IC 95% (superior)", f"{ic_sup:.4f}")
    c4_.metric("N", f"{len(df):,}".replace(",", "."))

    st.markdown("**Teste t pareado** (H₀: média de D = 0)")
    if teste["p"] is None:
        st.info(teste["mensagem"])
    else:
        t1, t2, t3 = st.columns(3)
        t1.metric("Estatística t", f"{teste['t']:.4f}")
        t2.metric("Graus de liberdade", f"{teste['gl']}")
        t3.metric("Valor-p", f"{teste['p']:.4g}")
        if teste["p"] < 0.05:
            st.write("Há evidência de diferença média entre os modelos (p < 0,05).")
        else:
            st.write("Não há evidência de diferença média entre os modelos (p ≥ 0,05).")
        st.caption("Com N grande o teste detecta diferenças minúsculas; avalie também a "
                   "magnitude de D e a equivalência (aba Diferenças).")

    st.subheader("Dados simulados")
    st.dataframe(df.head(100), width="stretch")
    st.download_button("Baixar dados simulados (CSV)", df.to_csv(index=False), "simulacao.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Aba 3 — Superfícies
# --------------------------------------------------------------------------- #
with aba_sup:
    c1_, c2_ = st.columns(2)
    par = c1_.radio("Variáveis nos eixos", list(plots.PARES), horizontal=True)
    tipo = c2_.radio("Tipo de gráfico", ["Contorno", "Superfície 3D"], horizontal=True)
    nx, ny, nf = plots.PARES[par]

    padrao_faixa = (-float(alfa), float(alfa)) if regiao == "[−α, α]" else (-1.0, 1.0)
    faixa = st.slider("Faixa dos eixos", -4.0, 4.0, padrao_faixa, 0.05, key=f"faixa_{regiao}_{alfa}")
    nivel = st.slider(f"Nível fixo de {nf}", -4.0, 4.0, 0.0, 0.05, key=f"nivel_{nf}")

    sobrepor = False
    tol = 0.1
    if tipo == "Contorno":
        sobrepor = st.checkbox(f"Sobrepor pontos Monte Carlo com {nf} próximo do nível escolhido")
        if sobrepor:
            tol = st.slider("Tolerância", 0.01, 1.0, 0.1, 0.01)

    if faixa[1] <= faixa[0]:
        st.error("A faixa dos eixos deve ter mínimo menor que o máximo.")
    else:
        f1, f2, fd = plots.figuras_superficie(
            par, faixa, nivel, coefs1, coefs2, tipo,
            df_pontos=df.sample(min(len(df), 5000), random_state=0) if sobrepor else None,
            tolerancia=tol if sobrepor else None,
        )
        cols = st.columns(3)
        for coluna, fig in zip(cols, (f1, f2, fd)):
            coluna.plotly_chart(fig, width="stretch")
        st.caption("Y1 e Y2 usam a mesma escala de cores; a diferença usa escala divergente centrada em 0.")

# --------------------------------------------------------------------------- #
# Aba 4 — Diferenças
# --------------------------------------------------------------------------- #
with aba_dif:
    # --- Equivalência (opcional) ---
    delta = None
    usar_delta = st.checkbox("Definir limite de equivalência (±δ)")
    if usar_delta:
        delta = float(st.number_input("δ", min_value=0.0, value=1.0, step=0.1, format="%.4f"))
        prop = sim.proporcao_equivalencia(df["D"].to_numpy(), delta)
        st.metric(f"Proporção de amostras com |D| ≤ {delta:g}", f"{prop:.2%}")

    # --- Histograma ---
    st.subheader("Histograma de D")
    sobrepor_y = st.checkbox("Sobrepor histogramas de Y1 e Y2")
    st.plotly_chart(
        plots.histograma_d(
            df["D"].to_numpy(), media_d, (ic_inf, ic_sup),
            df["Y1"].to_numpy() if sobrepor_y else None,
            df["Y2"].to_numpy() if sobrepor_y else None,
        ),
        width="stretch",
    )

    # --- Faixas ---
    st.subheader("Análise por faixas dos fatores")
    n_faixas = st.slider("Número de faixas", 2, 5, 3)
    padrao_cortes = np.linspace(-0.5, 0.5, n_faixas - 1)
    colunas_cortes = st.columns(n_faixas - 1)
    cortes = [
        float(c.number_input(f"Limite {i + 1}", value=float(round(v, 3)), step=0.1,
                             key=f"corte_{n_faixas}_{i}"))
        for i, (c, v) in enumerate(zip(colunas_cortes, padrao_cortes))
    ]
    if any(b <= a for a, b in zip(cortes, cortes[1:])):
        st.error("Os limites das faixas devem ser estritamente crescentes.")
    else:
        tabelas = {f: sim.analise_por_faixas(df, f, cortes, delta) for f in FATORES}
        st.dataframe(pd.concat(tabelas.values(), ignore_index=True).style.format(
            {c: "{:.4f}" for c in ["Média D", "IC95% inf", "IC95% sup", "P2,5% (D)", "P97,5% (D)"]}
            | ({"Prop. |D| ≤ δ": "{:.2%}"} if delta is not None else {}), na_rep="—"),
            hide_index=True, width="stretch")
        st.plotly_chart(plots.forest_plot(tabelas, delta), width="stretch")
        st.caption("Barra grossa: IC 95% da média de D. Barra fina: intervalo de 95% das diferenças "
                   "individuais (percentis 2,5% e 97,5%).")

    # --- D vs X e Bland-Altman ---
    st.subheader("D versus cada fator")
    st.plotly_chart(plots.dispersao_d_vs_x(df), width="stretch")

    st.subheader("Bland-Altman")
    st.plotly_chart(plots.bland_altman_fig(df["Y1"].to_numpy(), df["Y2"].to_numpy()),
                    width="stretch")

# --------------------------------------------------------------------------- #
# Aba 5 — ANOVA
# --------------------------------------------------------------------------- #
with aba_anova:
    anova.render_aba(coefs1, coefs2, seed)
