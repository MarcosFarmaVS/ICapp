"""Gráficos interativos (Plotly) para a comparação dos modelos CCD × BBD."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from models import modelo_quadratico
from simulation import FATORES, bland_altman

PARES: dict[str, tuple[str, str, str]] = {
    # nome do par -> (eixo x, eixo y, fator fixo)
    "X1-X2": ("X1", "X2", "X3"),
    "X1-X3": ("X1", "X3", "X2"),
    "X2-X3": ("X2", "X3", "X1"),
}

COR_Y1 = "#1f77b4"
COR_Y2 = "#ff7f0e"
COR_D = "#2ca02c"


def grade(
    par: str, faixa: tuple[float, float], nivel_fixo: float, n: int = 50
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Cria uma grade n×n para o par de eixos, com o terceiro fator fixo.

    Returns:
        (eixo_u, eixo_v, malhas), onde ``malhas`` mapeia 'X1','X2','X3' para
        arrays n×n (linhas = eixo y, colunas = eixo x).
    """
    nx, ny, nf = PARES[par]
    u = np.linspace(faixa[0], faixa[1], n)
    v = np.linspace(faixa[0], faixa[1], n)
    U, V = np.meshgrid(u, v)
    return u, v, {nx: U, ny: V, nf: np.full_like(U, nivel_fixo)}


def _fig_contorno(u, v, z, titulo, nx, ny, escala, zmin, zmax, zmid=None, pontos=None) -> go.Figure:
    """Contorno preenchido com limites de cor fixos (para comparar painéis)."""
    passo = (zmax - zmin) / 15 if zmax > zmin else 1.0
    fig = go.Figure(
        go.Contour(
            x=u, y=v, z=z, colorscale=escala, zmin=zmin, zmax=zmax, zmid=zmid,
            contours=dict(start=zmin, end=zmax, size=passo),
            colorbar=dict(title="", len=0.9),
        )
    )
    if pontos is not None and len(pontos):
        fig.add_trace(
            go.Scatter(
                x=pontos[nx], y=pontos[ny], mode="markers", name="Pontos MC",
                marker=dict(size=3, color="rgba(0,0,0,0.35)"), showlegend=False,
            )
        )
    fig.update_layout(title=titulo, xaxis_title=nx, yaxis_title=ny, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def _fig_superficie(u, v, z, titulo, nx, ny, escala, zmin, zmax, zmid=None) -> go.Figure:
    """Superfície 3D com limites de cor fixos."""
    fig = go.Figure(
        go.Surface(x=u, y=v, z=z, colorscale=escala, cmin=zmin, cmax=zmax, cmid=zmid,
                   colorbar=dict(len=0.7))
    )
    fig.update_layout(
        title=titulo, margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(xaxis_title=nx, yaxis_title=ny, zaxis_title="Y"),
    )
    return fig


def figuras_superficie(
    par: str,
    faixa: tuple[float, float],
    nivel_fixo: float,
    coefs1: Mapping[str, float],
    coefs2: Mapping[str, float],
    tipo: str = "Contorno",
    df_pontos: pd.DataFrame | None = None,
    tolerancia: float | None = None,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    """Gera as figuras de Y1, Y2 (mesma escala de cores) e D = Y1 − Y2 (divergente em 0).

    Args:
        par: 'X1-X2', 'X1-X3' ou 'X2-X3'.
        faixa: intervalo dos dois eixos.
        nivel_fixo: valor do terceiro fator.
        tipo: 'Contorno' ou 'Superfície 3D'.
        df_pontos: se informado (apenas contorno), sobrepõe os pontos Monte Carlo
            com |fator fixo − nível| ≤ tolerância.
        tolerancia: tolerância usada para selecionar os pontos.
    """
    nx, ny, nf = PARES[par]
    u, v, m = grade(par, faixa, nivel_fixo)
    z1 = modelo_quadratico(m["X1"], m["X2"], m["X3"], coefs1)
    z2 = modelo_quadratico(m["X1"], m["X2"], m["X3"], coefs2)
    zd = z1 - z2

    zmin, zmax = float(min(z1.min(), z2.min())), float(max(z1.max(), z2.max()))
    lim = float(np.abs(zd).max()) or 1.0  # evita escala degenerada quando D = 0

    pontos = None
    if df_pontos is not None and tolerancia is not None and tipo == "Contorno":
        pontos = df_pontos[np.abs(df_pontos[nf] - nivel_fixo) <= tolerancia]

    sub = f"{nf} = {nivel_fixo:g}"
    if tipo == "Contorno":
        f1 = _fig_contorno(u, v, z1, f"Y1 (CCD) — {sub}", nx, ny, "Viridis", zmin, zmax, pontos=pontos)
        f2 = _fig_contorno(u, v, z2, f"Y2 (BBD) — {sub}", nx, ny, "Viridis", zmin, zmax, pontos=pontos)
        fd = _fig_contorno(u, v, zd, f"D = Y1 − Y2 — {sub}", nx, ny, "RdBu", -lim, lim, zmid=0, pontos=pontos)
    else:
        f1 = _fig_superficie(u, v, z1, f"Y1 (CCD) — {sub}", nx, ny, "Viridis", zmin, zmax)
        f2 = _fig_superficie(u, v, z2, f"Y2 (BBD) — {sub}", nx, ny, "Viridis", zmin, zmax)
        fd = _fig_superficie(u, v, zd, f"D = Y1 − Y2 — {sub}", nx, ny, "RdBu", -lim, lim, zmid=0)
    return f1, f2, fd


def histograma_d(
    d: np.ndarray,
    media: float,
    ic: tuple[float, float],
    y1: np.ndarray | None = None,
    y2: np.ndarray | None = None,
) -> go.Figure:
    """Histograma de D com a média e o IC 95% marcados.

    Se ``y1`` e ``y2`` forem informados, sobrepõe os histogramas de Y1 e Y2.
    """
    fig = go.Figure()
    sobrepor = y1 is not None and y2 is not None
    if sobrepor:
        fig.add_trace(go.Histogram(x=y1, name="Y1 (CCD)", marker_color=COR_Y1, opacity=0.5, nbinsx=60))
        fig.add_trace(go.Histogram(x=y2, name="Y2 (BBD)", marker_color=COR_Y2, opacity=0.5, nbinsx=60))
    fig.add_trace(go.Histogram(x=d, name="D = Y1 − Y2", marker_color=COR_D, opacity=0.7, nbinsx=60))
    fig.update_layout(barmode="overlay", xaxis_title="Valor", yaxis_title="Frequência",
                      title="Distribuição de D" + (" (com Y1 e Y2)" if sobrepor else ""))
    if np.all(np.isfinite(ic)):
        fig.add_vrect(x0=ic[0], x1=ic[1], fillcolor="red", opacity=0.2, line_width=0,
                      annotation_text="IC 95% da média", annotation_position="top left")
    fig.add_vline(x=media, line_color="red", line_width=2, annotation_text=f"média = {media:.3g}")
    return fig


def forest_plot(tabelas: Mapping[str, pd.DataFrame], delta: float | None = None) -> go.Figure:
    """Gráfico de intervalos de D por faixa de cada fator, com linha em D = 0.

    Barra grossa = IC 95% da média; barra fina = intervalo de 95% das diferenças
    individuais (percentis 2,5% e 97,5%). Se ``delta`` for dado, marca ±δ.
    """
    fatores = list(tabelas)
    fig = make_subplots(rows=1, cols=len(fatores), subplot_titles=fatores, shared_xaxes=True)
    for i, f in enumerate(fatores, start=1):
        t = tabelas[f]
        y = t["Faixa"].tolist()
        media = t["Média D"].to_numpy(float)
        fig.add_trace(
            go.Scatter(
                x=media, y=y, mode="markers", name="Intervalo de 95% das diferenças",
                marker=dict(color="rgba(120,120,120,0.9)", size=1), showlegend=(i == 1),
                error_x=dict(type="data", symmetric=False, thickness=1.5, width=6,
                             color="rgba(120,120,120,0.9)",
                             array=(t["P97,5% (D)"].to_numpy(float) - media),
                             arrayminus=(media - t["P2,5% (D)"].to_numpy(float))),
            ), row=1, col=i,
        )
        fig.add_trace(
            go.Scatter(
                x=media, y=y, mode="markers", name="Média de D (IC 95%)",
                marker=dict(color=COR_D, size=9), showlegend=(i == 1),
                error_x=dict(type="data", symmetric=False, thickness=4, width=0, color=COR_D,
                             array=(t["IC95% sup"].to_numpy(float) - media),
                             arrayminus=(media - t["IC95% inf"].to_numpy(float))),
            ), row=1, col=i,
        )
        fig.add_vline(x=0, line_dash="dash", line_color="black", row=1, col=i)
        if delta is not None:
            fig.add_vrect(x0=-delta, x1=delta, fillcolor="green", opacity=0.08, line_width=0, row=1, col=i)
        fig.update_xaxes(title_text="D = Y1 − Y2", row=1, col=i)
    fig.update_layout(title="Diferença D por faixa de cada fator", height=380,
                      legend=dict(orientation="h", y=-0.3))
    return fig


def dispersao_d_vs_x(df: pd.DataFrame, max_pontos: int = 5000, seed: int = 0) -> go.Figure:
    """D versus cada X (scatter com transparência e curva de tendência quadrática)."""
    amostra = df.sample(min(max_pontos, len(df)), random_state=seed) if len(df) > max_pontos else df
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"D × {f}" for f in FATORES], shared_yaxes=True)
    for i, f in enumerate(FATORES, start=1):
        fig.add_trace(
            go.Scattergl(x=amostra[f], y=amostra["D"], mode="markers", name="Amostras",
                         marker=dict(size=4, color=COR_Y1, opacity=0.15), showlegend=(i == 1)),
            row=1, col=i,
        )
        # Tendência: ajuste de grau 2 (D é quadrático em cada X) sobre todos os pontos.
        if df[f].nunique() > 3:
            coef = np.polyfit(df[f], df["D"], 2)
            xs = np.linspace(df[f].min(), df[f].max(), 100)
            fig.add_trace(
                go.Scatter(x=xs, y=np.polyval(coef, xs), mode="lines", name="Tendência (grau 2)",
                           line=dict(color="red", width=3), showlegend=(i == 1)),
                row=1, col=i,
            )
        fig.add_hline(y=0, line_dash="dash", line_color="black", row=1, col=i)
        fig.update_xaxes(title_text=f, row=1, col=i)
    fig.update_yaxes(title_text="D = Y1 − Y2", col=1)
    fig.update_layout(height=400, title="Diferença D em função de cada fator")
    return fig


def bland_altman_fig(
    y1: np.ndarray, y2: np.ndarray, max_pontos: int = 5000, seed: int = 0
) -> go.Figure:
    """Gráfico de Bland-Altman: D versus (Y1+Y2)/2, com viés e limites de concordância."""
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    d, media = y1 - y2, (y1 + y2) / 2
    ba = bland_altman(y1, y2)
    if len(d) > max_pontos:
        idx = np.random.default_rng(seed).choice(len(d), max_pontos, replace=False)
        d_plot, m_plot = d[idx], media[idx]
    else:
        d_plot, m_plot = d, media
    fig = go.Figure(
        go.Scattergl(x=m_plot, y=d_plot, mode="markers", name="Amostras",
                     marker=dict(size=4, color=COR_Y1, opacity=0.2))
    )
    fig.add_hline(y=ba["vies"], line_color="red", annotation_text=f"viés = {ba['vies']:.3g}")
    fig.add_hline(y=ba["superior"], line_dash="dash", line_color="gray",
                  annotation_text=f"+1,96 DP = {ba['superior']:.3g}")
    fig.add_hline(y=ba["inferior"], line_dash="dash", line_color="gray",
                  annotation_text=f"−1,96 DP = {ba['inferior']:.3g}")
    fig.update_layout(title="Bland-Altman", xaxis_title="(Y1 + Y2) / 2",
                      yaxis_title="D = Y1 − Y2", height=450)
    return fig
