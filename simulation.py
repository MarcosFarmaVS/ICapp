"""Simulação Monte Carlo e estatísticas para a comparação dos dois modelos.

Funções puras (sem dependência do Streamlit), para facilitar testes.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from models import modelo_quadratico

FATORES: list[str] = ["X1", "X2", "X3"]


def gerar_amostras(
    n: int,
    medias: Sequence[float],
    dps: Sequence[float],
    seed: int | None,
    truncar: bool = False,
    limites: tuple[float, float] = (-1.0, 1.0),
) -> pd.DataFrame:
    """Gera N amostras normais independentes de X1, X2 e X3.

    Com ``truncar=True`` usa a normal truncada em ``limites`` (sem descartar
    amostras), de modo que todas ficam dentro da região experimental.

    Args:
        n: número de amostras.
        medias: média de cada fator (X1, X2, X3).
        dps: desvio-padrão de cada fator.
        seed: semente aleatória (reprodutibilidade).
        truncar: se True, trunca as amostras em ``limites``.
        limites: (mínimo, máximo) da região experimental.

    Returns:
        DataFrame com colunas X1, X2, X3.
    """
    rng = np.random.default_rng(seed)
    lo, hi = limites
    colunas: dict[str, np.ndarray] = {}
    for nome, mu, sd in zip(FATORES, medias, dps):
        if sd <= 0:
            # DP nulo: valor constante (limitado à região, se houver truncamento).
            valor = float(np.clip(mu, lo, hi)) if truncar else float(mu)
            colunas[nome] = np.full(n, valor)
        elif truncar:
            a, b = (lo - mu) / sd, (hi - mu) / sd
            colunas[nome] = stats.truncnorm.rvs(a, b, loc=mu, scale=sd, size=n, random_state=rng)
        else:
            colunas[nome] = rng.normal(mu, sd, size=n)
    return pd.DataFrame(colunas)


def simular(
    n: int,
    medias: Sequence[float],
    dps: Sequence[float],
    seed: int | None,
    truncar: bool,
    limites: tuple[float, float],
    coefs1: Mapping[str, float],
    coefs2: Mapping[str, float],
) -> pd.DataFrame:
    """Executa a simulação Monte Carlo.

    Returns:
        DataFrame com X1, X2, X3, Y1, Y2 e D = Y1 − Y2.
    """
    df = gerar_amostras(n, medias, dps, seed, truncar, limites)
    df["Y1"] = modelo_quadratico(df["X1"], df["X2"], df["X3"], coefs1)
    df["Y2"] = modelo_quadratico(df["X1"], df["X2"], df["X3"], coefs2)
    df["D"] = df["Y1"] - df["Y2"]
    return df


def estatisticas_descritivas(df: pd.DataFrame, colunas: Sequence[str] = ("Y1", "Y2", "D")) -> pd.DataFrame:
    """Média, DP, percentis 2,5% e 97,5%, mínimo e máximo de cada coluna."""
    linhas = {}
    for c in colunas:
        x = df[c].to_numpy(float)
        linhas[c] = {
            "Média": x.mean(),
            "DP": x.std(ddof=1) if len(x) > 1 else np.nan,
            "P2,5%": np.percentile(x, 2.5),
            "P97,5%": np.percentile(x, 97.5),
            "Mínimo": x.min(),
            "Máximo": x.max(),
        }
    return pd.DataFrame(linhas).T


def ic_media(x: np.ndarray, conf: float = 0.95) -> tuple[float, float, float]:
    """Média e IC (t de Student) da média. Retorna (média, inferior, superior)."""
    x = np.asarray(x, float)
    n = len(x)
    media = float(x.mean()) if n else np.nan
    if n < 2:
        return media, np.nan, np.nan
    ep = x.std(ddof=1) / np.sqrt(n)
    if ep == 0:
        return media, media, media
    t = stats.t.ppf(0.5 + conf / 2, n - 1)
    return media, float(media - t * ep), float(media + t * ep)


def teste_t_pareado(y1: np.ndarray, y2: np.ndarray) -> dict[str, float | str | None]:
    """Teste t pareado de Y1 contra Y2 (H0: média de D = 0).

    Se todas as diferenças forem constantes (DP de D = 0) o teste não é definido;
    nesse caso devolve t e p como None e uma mensagem explicativa.
    """
    d = np.asarray(y1, float) - np.asarray(y2, float)
    gl = len(d) - 1
    if len(d) < 2 or np.ptp(d) == 0:
        return {
            "t": None, "gl": gl, "p": None,
            "mensagem": "Diferenças constantes (DP de D = 0): o teste t não é definido.",
        }
    res = stats.ttest_rel(y1, y2)
    return {"t": float(res.statistic), "gl": gl, "p": float(res.pvalue), "mensagem": ""}


def proporcao_equivalencia(d: np.ndarray, delta: float) -> float:
    """Proporção de amostras com |D| ≤ δ."""
    d = np.asarray(d, float)
    return float(np.mean(np.abs(d) <= delta)) if len(d) else np.nan


def rotulos_faixas(cortes: Sequence[float]) -> list[str]:
    """Rótulos das faixas definidas pelos cortes (3 faixas → baixo/médio/alto)."""
    cortes = sorted(cortes)
    if len(cortes) == 2:
        return [f"baixo (< {cortes[0]:g})", f"médio ({cortes[0]:g} a {cortes[1]:g})", f"alto (> {cortes[1]:g})"]
    bordas = [-np.inf, *cortes, np.inf]
    rotulos = []
    for i in range(len(bordas) - 1):
        if i == 0:
            rotulos.append(f"≤ {bordas[1]:g}")
        elif i == len(bordas) - 2:
            rotulos.append(f"> {bordas[-2]:g}")
        else:
            rotulos.append(f"({bordas[i]:g}; {bordas[i + 1]:g}]")
    return rotulos


def analise_por_faixas(
    df: pd.DataFrame,
    fator: str,
    cortes: Sequence[float],
    delta: float | None = None,
) -> pd.DataFrame:
    """Resume D por faixas de um fator.

    Por faixa: n, média de D, IC 95% da média, intervalo de 95% das diferenças
    individuais (percentis 2,5 e 97,5) e, se ``delta`` for informado, a
    proporção com |D| ≤ δ.

    Args:
        df: resultado da simulação (colunas do fator e D).
        fator: 'X1', 'X2' ou 'X3'.
        cortes: limites entre faixas (n_faixas − 1 valores).
        delta: limite de equivalência (opcional).
    """
    cortes = sorted(cortes)
    rotulos = rotulos_faixas(cortes)
    # right=True → intervalos (a; b]; o primeiro vai de −∞ até o 1º corte.
    faixa = pd.cut(df[fator], bins=[-np.inf, *cortes, np.inf], labels=rotulos, right=True)
    linhas = []
    for rotulo in rotulos:
        d = df.loc[faixa == rotulo, "D"].to_numpy(float)
        if len(d) == 0:
            linha = dict.fromkeys(
                ["Média D", "IC95% inf", "IC95% sup", "P2,5% (D)", "P97,5% (D)"], np.nan
            )
        else:
            media, lo, hi = ic_media(d)
            linha = {
                "Média D": media, "IC95% inf": lo, "IC95% sup": hi,
                "P2,5% (D)": np.percentile(d, 2.5), "P97,5% (D)": np.percentile(d, 97.5),
            }
        linha = {"Fator": fator, "Faixa": rotulo, "n": len(d), **linha}
        if delta is not None:
            linha["Prop. |D| ≤ δ"] = proporcao_equivalencia(d, delta) if len(d) else np.nan
        linhas.append(linha)
    return pd.DataFrame(linhas)


def bland_altman(y1: np.ndarray, y2: np.ndarray) -> dict[str, float]:
    """Viés (média de D) e limites de concordância (viés ± 1,96·DP de D)."""
    d = np.asarray(y1, float) - np.asarray(y2, float)
    vies = float(d.mean())
    dp = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"vies": vies, "inferior": vies - 1.96 * dp, "superior": vies + 1.96 * dp}
