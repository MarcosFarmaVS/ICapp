"""Aba ANOVA: experimento simulado com ruído (CCD e BBD), ajuste OLS e tabela ANOVA.

As funções de cálculo são puras (sem Streamlit); ``render_aba`` monta a interface.
Todos os fatores estão em unidades codificadas.
"""
from __future__ import annotations

from itertools import product
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from models import ALFA_CCD_ROTACIONAL, modelo_quadratico

FATORES = ["X1", "X2", "X3"]

# Nome do termo -> (grupo, função que calcula a coluna a partir do DataFrame de pontos).
TERMOS_ANOVA: dict[str, tuple[str, callable]] = {
    "X1": ("Linear", lambda d: d["X1"]),
    "X2": ("Linear", lambda d: d["X2"]),
    "X3": ("Linear", lambda d: d["X3"]),
    "X1*X1": ("Quadrado", lambda d: d["X1"] ** 2),
    "X2*X2": ("Quadrado", lambda d: d["X2"] ** 2),
    "X3*X3": ("Quadrado", lambda d: d["X3"] ** 2),
    "X1*X2": ("Interações (2 fatores)", lambda d: d["X1"] * d["X2"]),
    "X1*X3": ("Interações (2 fatores)", lambda d: d["X1"] * d["X3"]),
    "X2*X3": ("Interações (2 fatores)", lambda d: d["X2"] * d["X3"]),
}
GRUPOS = ["Linear", "Quadrado", "Interações (2 fatores)"]
RECUO = "    "
TRACO = "—"


# --------------------------------------------------------------------------- #
# Delineamentos e geração dos dados
# --------------------------------------------------------------------------- #
def pontos_ccd(alfa: float, n_centro: int) -> pd.DataFrame:
    """CCD de 3 fatores: 8 fatoriais (±1), 6 axiais (±α) e ``n_centro`` pontos centrais."""
    linhas = [("Fatorial", *p) for p in product((-1.0, 1.0), repeat=3)]
    for i in range(3):
        for s in (-1.0, 1.0):
            p = [0.0, 0.0, 0.0]
            p[i] = s * float(alfa)
            linhas.append(("Axial", *p))
    linhas += [("Central", 0.0, 0.0, 0.0)] * int(n_centro)
    return _montar_pontos(linhas)


def pontos_bbd(n_centro: int) -> pd.DataFrame:
    """BBD de 3 fatores: 12 pontos de aresta (±1 em dois fatores, 0 no outro) e ``n_centro`` centrais."""
    linhas = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for a, b in product((-1.0, 1.0), repeat=2):
            p = [0.0, 0.0, 0.0]
            p[i], p[j] = a, b
            linhas.append(("Aresta", *p))
    linhas += [("Central", 0.0, 0.0, 0.0)] * int(n_centro)
    return _montar_pontos(linhas)


def _montar_pontos(linhas: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(linhas, columns=["Tipo", *FATORES])
    df.insert(0, "Ensaio", np.arange(1, len(df) + 1))
    return df


def simular_ensaios(
    pontos: pd.DataFrame, coefs: Mapping[str, float], cv_pct: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Acrescenta ``Y previsto`` (modelo) e ``Y`` = previsto + N(0, (CV%/100)·|previsto|)."""
    df = pontos.copy()
    previsto = np.asarray(modelo_quadratico(df["X1"], df["X2"], df["X3"], coefs), float)
    ruido = rng.normal(0.0, 1.0, size=len(df)) * (cv_pct / 100.0) * np.abs(previsto)
    df["Y previsto"] = previsto
    df["Y"] = previsto + ruido
    return df


def gerar_experimento(
    delineamento: str, coefs: Mapping[str, float], seed: int, cv_pct: float,
    alfa: float = ALFA_CCD_ROTACIONAL, n_centro: int | None = None,
) -> pd.DataFrame:
    """Pontos + resposta simulada. Fluxos de ruído independentes por delineamento (mesma seed)."""
    if delineamento == "CCD":
        pontos = pontos_ccd(alfa, 6 if n_centro is None else n_centro)
        rng = np.random.default_rng([int(seed), 1])
    else:
        pontos = pontos_bbd(3 if n_centro is None else n_centro)
        rng = np.random.default_rng([int(seed), 2])
    return simular_ensaios(pontos, coefs, cv_pct, rng)


# --------------------------------------------------------------------------- #
# Ajuste e ANOVA
# --------------------------------------------------------------------------- #
def matriz_projeto(df: pd.DataFrame, termos: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Matriz X (intercepto + termos selecionados) e a lista de nomes das colunas."""
    nomes = ["Intercepto", *termos]
    cols = [np.ones(len(df))] + [np.asarray(TERMOS_ANOVA[t][1](df), float) for t in termos]
    return np.column_stack(cols), nomes


def _sqe(X: np.ndarray, y: np.ndarray) -> float:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    return float(r @ r)


def _razao(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or not np.isfinite(num) or not np.isfinite(den) or den <= 0:
        return None
    return num / den


def _pvalor(f: float | None, gl1: int, gl2: int) -> float | None:
    if f is None or gl1 <= 0 or gl2 <= 0:
        return None
    return float(stats.f.sf(f, gl1, gl2))


def tabela_anova(df: pd.DataFrame, termos: Sequence[str]) -> dict:
    """Ajusta o modelo por OLS e monta a ANOVA com SQ ajustada (soma extra de quadrados).

    Args:
        df: ensaios com colunas X1, X2, X3, Tipo ('Central' identifica as réplicas) e Y.
        termos: termos incluídos (chaves de ``TERMOS_ANOVA``).

    Returns:
        dict com ``linhas`` (lista de dicts: fonte, nivel, gl, sq, qm, f, p), ``coefs``
        (nome -> valor ajustado), ``r2``, ``r2aj``, ``r2pred``, ``gl_erro`` e ``erro_puro``
        (False se não há réplicas suficientes).

    Raises:
        ValueError: sem termos ou matriz de projeto singular.
    """
    termos = [t for t in TERMOS_ANOVA if t in set(termos)]  # ordem canônica
    if not termos:
        raise ValueError("Selecione ao menos um termo.")
    y = df["Y"].to_numpy(float)
    n = len(y)
    X, nomes = matriz_projeto(df, termos)
    p = X.shape[1]
    if np.linalg.matrix_rank(X) < p:
        raise ValueError("Matriz de projeto singular: os termos escolhidos não são estimáveis com estes ensaios.")

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    sqe = float(res @ res)
    sqt = float(((y - y.mean()) ** 2).sum())
    gl_erro = n - p
    qme = sqe / gl_erro if gl_erro > 0 else None

    def linha(fonte, nivel, gl, sq, comparar=True):
        qm = sq / gl if gl > 0 else None
        f = _razao(qm, qme) if comparar else None
        return {"fonte": fonte, "nivel": nivel, "gl": gl, "sq": sq, "qm": qm, "f": f,
                "p": _pvalor(f, gl, gl_erro)}

    def sq_extra(remover: list[str]) -> float:
        """SQE do modelo sem as colunas ``remover`` menos o SQE do modelo completo."""
        manter = [i for i, nome in enumerate(nomes) if nome not in remover]
        return _sqe(X[:, manter], y) - sqe

    linhas = [linha("Modelo", 0, p - 1, sqt - sqe)]
    for grupo in GRUPOS:
        do_grupo = [t for t in termos if TERMOS_ANOVA[t][0] == grupo]
        if not do_grupo:
            continue
        linhas.append(linha(grupo, 1, len(do_grupo), sq_extra(do_grupo)))
        for t in do_grupo:
            linhas.append(linha(t, 2, 1, sq_extra([t])))
    linhas.append(linha("Erro", 0, gl_erro, sqe, comparar=False))

    # Erro puro (réplicas dos pontos centrais) e falta de ajuste.
    yc = df.loc[df["Tipo"] == "Central", "Y"].to_numpy(float)
    gl_ep = len(yc) - 1
    erro_puro = gl_ep > 0 and gl_erro > 0
    if erro_puro:
        sq_ep = float(((yc - yc.mean()) ** 2).sum())
        qm_ep = sq_ep / gl_ep
        sq_fa, gl_fa = max(sqe - sq_ep, 0.0), gl_erro - gl_ep
        qm_fa = sq_fa / gl_fa if gl_fa > 0 else None
        f_fa = _razao(qm_fa, qm_ep)
        linhas.append({"fonte": "Falta de ajuste", "nivel": 1, "gl": gl_fa, "sq": sq_fa, "qm": qm_fa,
                       "f": f_fa, "p": _pvalor(f_fa, gl_fa, gl_ep)})
        linhas.append({"fonte": "Erro puro", "nivel": 1, "gl": gl_ep, "sq": sq_ep, "qm": qm_ep,
                       "f": None, "p": None})
    linhas.append({"fonte": "Total", "nivel": 0, "gl": n - 1, "sq": sqt, "qm": None, "f": None, "p": None})

    # R², R² ajustado e R² predito (PRESS).
    r2 = 1 - sqe / sqt if sqt > 0 else None
    r2aj = 1 - qme / (sqt / (n - 1)) if (sqt > 0 and qme is not None) else None
    q, _ = np.linalg.qr(X)
    h = (q ** 2).sum(axis=1)
    if np.all(h < 1 - 1e-9) and sqt > 0:
        r2pred = 1 - float(((res / (1 - h)) ** 2).sum()) / sqt
    else:
        r2pred = None

    return {"linhas": linhas, "coefs": dict(zip(nomes, beta.tolist())), "r2": r2, "r2aj": r2aj,
            "r2pred": r2pred, "gl_erro": gl_erro, "erro_puro": erro_puro}


# --------------------------------------------------------------------------- #
# Formatação (vírgula decimal)
# --------------------------------------------------------------------------- #
def _num(x: float | None, casas: int) -> str:
    return TRACO if x is None or not np.isfinite(x) else f"{x:.{casas}f}".replace(".", ",")


def _fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return TRACO
    return "< 0,001" if p < 0.001 else _num(p, 3)


def formatar_tabela(res: dict) -> pd.DataFrame:
    """Tabela ANOVA como texto: Fonte | GL | SQ (Aj.) | QM (Aj.) | Valor F | Valor P."""
    linhas = []
    for r in res["linhas"]:
        linhas.append({
            "Fonte": RECUO * r["nivel"] + r["fonte"],
            "GL": str(r["gl"]),
            "SQ (Aj.)": _num(r["sq"], 2),
            "QM (Aj.)": _num(r["qm"], 2) if r["qm"] is not None else "",
            "Valor F": _num(r["f"], 2) if r["f"] is not None else "",
            "Valor P": _fmt_p(r["p"]) if r["p"] is not None else "",
        })
    return pd.DataFrame(linhas)


def _sig(x: float) -> str:
    return f"{abs(x):.4g}".replace(".", ",")


def equacao(coefs: Mapping[str, float]) -> str:
    """Equação ajustada em unidades codificadas, ex.: ``Y = 17,8 + 34,5 X1 − 1,181 X2``."""
    b0 = coefs["Intercepto"]
    texto = "Y = " + ("−" if b0 < 0 else "") + _sig(b0)
    for nome, v in coefs.items():
        if nome == "Intercepto":
            continue
        texto += f" {'−' if v < 0 else '+'} {_sig(v)} {nome}"
    return texto


def _pct(x: float | None) -> str:
    return TRACO if x is None else _num(100 * x, 2) + "%"


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
def render_aba(coefs1: Mapping[str, float], coefs2: Mapping[str, float], seed: int) -> None:
    """Desenha a aba ANOVA (CCD com ``coefs1`` e BBD com ``coefs2``)."""
    import streamlit as st

    st.subheader("ANOVA de um experimento simulado")
    c1, c2, c3, c4 = st.columns(4)
    alfa = float(c1.number_input("α (axiais do CCD)", 0.1, 5.0, float(round(ALFA_CCD_ROTACIONAL, 3)),
                                 step=0.001, format="%.3f", key="anova_alfa"))
    n_ccd = int(c2.number_input("Pontos centrais CCD", 1, 50, 6, step=1, key="anova_n_ccd"))
    n_bbd = int(c3.number_input("Pontos centrais BBD", 1, 50, 3, step=1, key="anova_n_bbd"))
    cv = float(c4.number_input("CV (%)", 0.0, 100.0, 3.0, step=0.5, format="%.4f", key="anova_cv"))
    st.caption(f"Semente (barra lateral): {seed}. Ruído normal com média 0 e desvio-padrão = CV% × |Y previsto|. "
               f"Total de ensaios: CCD = {14 + n_ccd}, BBD = {12 + n_bbd}.")

    configs = [("CCD", "Y1", coefs1, "ccd"), ("BBD", "Y2", coefs2, "bbd")]
    for coluna, (nome, resp, coefs, k) in zip(st.columns(2), configs):
        with coluna:
            st.markdown(f"### {nome} ({resp})")
            dados = gerar_experimento(nome, coefs, seed, cv, alfa, n_ccd if nome == "CCD" else n_bbd)
            with st.expander(f"Tabela de ensaios — {nome}"):
                st.dataframe(dados, hide_index=True, width="stretch")
                st.download_button("Baixar ensaios (CSV)", dados.to_csv(index=False),
                                   f"ensaios_{k}.csv", "text/csv", key=f"anova_dl_{k}")

            st.markdown("**Termos do modelo**")
            selecionados = []
            for grupo in GRUPOS:
                do_grupo = [t for t, (g, _) in TERMOS_ANOVA.items() if g == grupo]
                for cc, t in zip(st.columns(3), do_grupo):
                    if cc.checkbox(t, value=True, key=f"anova_{k}_{t}"):
                        selecionados.append(t)

            if not selecionados:
                st.warning("Selecione ao menos um termo.")
                continue
            try:
                res = tabela_anova(dados, selecionados)
            except ValueError as exc:
                st.warning(str(exc))
                continue

            st.dataframe(formatar_tabela(res), hide_index=True, width="stretch")
            if not res["erro_puro"]:
                st.info("Sem réplicas suficientes nos pontos centrais (ou sem GL de erro): "
                        "falta de ajuste e erro puro não são calculados.")
            st.markdown("**Equação de regressão (unidades codificadas)**")
            st.code(equacao(res["coefs"]), language="text", wrap_lines=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("R²", _pct(res["r2"]))
            m2.metric("R² ajustado", _pct(res["r2aj"]))
            m3.metric("R² predito", _pct(res["r2pred"]))
