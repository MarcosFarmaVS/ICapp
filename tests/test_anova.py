"""Testes da aba ANOVA. Execute com:  python tests/test_anova.py  (ou pytest)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import anova  # noqa: E402
import models as mdl  # noqa: E402

TODOS = list(anova.TERMOS_ANOVA)
SUBCONJUNTOS = [
    TODOS,
    [t for t in TODOS if t not in ("X2", "X1*X3")],
    ["X1", "X2", "X3"],
    ["X1", "X2", "X3", "X1*X1", "X2*X2", "X3*X3"],
]
CASOS = [("CCD", mdl.COEFS_PADRAO_CCD), ("BBD", mdl.COEFS_PADRAO_BBD)]


def _linhas(res: dict) -> dict:
    return {r["fonte"]: r for r in res["linhas"]}


def test_tamanhos_dos_delineamentos() -> None:
    assert len(anova.pontos_ccd(1.682, 6)) == 20
    assert len(anova.pontos_bbd(3)) == 15
    assert (anova.pontos_ccd(1.682, 6)["Tipo"] == "Axial").sum() == 6


def test_reprodutibilidade() -> None:
    a = anova.gerar_experimento("CCD", mdl.COEFS_PADRAO_CCD, 42, 3.0)
    b = anova.gerar_experimento("CCD", mdl.COEFS_PADRAO_CCD, 42, 3.0)
    c = anova.gerar_experimento("CCD", mdl.COEFS_PADRAO_CCD, 43, 3.0)
    assert a.equals(b) and not a["Y"].equals(c["Y"])


def test_somas_fecham() -> None:
    """Verificações 1 e 2: Modelo + Erro = Total (GL e SQ); Falta de ajuste + Erro puro = Erro."""
    for nome, coefs in CASOS:
        dados = anova.gerar_experimento(nome, coefs, 42, 3.0)
        for termos in SUBCONJUNTOS:
            L = _linhas(anova.tabela_anova(dados, termos))
            assert L["Modelo"]["gl"] + L["Erro"]["gl"] == L["Total"]["gl"]
            assert np.isclose(L["Modelo"]["sq"] + L["Erro"]["sq"], L["Total"]["sq"])
            assert L["Falta de ajuste"]["gl"] + L["Erro puro"]["gl"] == L["Erro"]["gl"]
            assert np.isclose(L["Falta de ajuste"]["sq"] + L["Erro puro"]["sq"], L["Erro"]["sq"])


def _formula(termos: list[str]) -> str:
    partes = []
    for t in termos:
        if "*" in t:
            a, b = t.split("*")
            partes.append(f"I({a}**2)" if a == b else f"{a}:{b}")
        else:
            partes.append(t)
    return "Y ~ " + " + ".join(partes)


def test_contra_statsmodels() -> None:
    """Verificação 3: F e P de cada termo e do modelo iguais ao statsmodels (anova_lm, typ=3)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    for nome, coefs in CASOS:
        dados = anova.gerar_experimento(nome, coefs, 42, 3.0)
        for termos in SUBCONJUNTOS:
            L = _linhas(anova.tabela_anova(dados, termos))
            ajuste = smf.ols(_formula(termos), data=dados).fit()
            tab = sm.stats.anova_lm(ajuste, typ=3)
            indice = {str(i).replace(" ", ""): i for i in tab.index}  # patsy normaliza espaços
            for t in termos:
                lin = tab.loc[indice[_formula([t])[4:].replace(" ", "")]]
                assert np.isclose(L[t]["f"], lin["F"], rtol=1e-6), (nome, t)
                assert np.isclose(L[t]["p"], lin["PR(>F)"], rtol=1e-6), (nome, t)
                assert np.isclose(L[t]["sq"], lin["sum_sq"], rtol=1e-6), (nome, t)
            assert np.isclose(L["Modelo"]["f"], ajuste.fvalue, rtol=1e-6)
            assert np.isclose(L["Modelo"]["p"], ajuste.f_pvalue, rtol=1e-6)
            assert np.isclose(L["Erro"]["sq"], ajuste.ssr, rtol=1e-6)


def test_grupo_retira_grupo_inteiro() -> None:
    """SQ do grupo = SQE sem o grupo todo − SQE completo (e não a soma das linhas individuais)."""
    import statsmodels.formula.api as smf

    dados = anova.gerar_experimento("CCD", mdl.COEFS_PADRAO_CCD, 42, 3.0)
    L = _linhas(anova.tabela_anova(dados, TODOS))
    completo = smf.ols(_formula(TODOS), data=dados).fit()
    for grupo in anova.GRUPOS:
        resto = [t for t in TODOS if anova.TERMOS_ANOVA[t][0] != grupo]
        reduzido = smf.ols(_formula(resto), data=dados).fit()
        assert np.isclose(L[grupo]["sq"], reduzido.ssr - completo.ssr, rtol=1e-9)
        if grupo == "Quadrado":  # colunas X² correlacionadas: grupo ≠ soma das linhas individuais
            soma = sum(L[t]["sq"] for t in TODOS if anova.TERMOS_ANOVA[t][0] == grupo)
            assert not np.isclose(L[grupo]["sq"], soma, rtol=1e-6)


def test_recupera_coeficientes_com_ruido_minimo() -> None:
    """Verificação 4: com CV% = 0,0001 os coeficientes ajustados reproduzem os da barra lateral."""
    mapa = {"Intercepto": "0", "X1": "1", "X2": "2", "X3": "3", "X1*X1": "11", "X2*X2": "22",
            "X3*X3": "33", "X1*X2": "12", "X1*X3": "13", "X2*X3": "23"}
    for nome, coefs in CASOS:
        dados = anova.gerar_experimento(nome, coefs, 42, 0.0001)
        ajustados = anova.tabela_anova(dados, TODOS)["coefs"]
        for termo, suf in mapa.items():
            assert abs(ajustados[termo] - coefs[suf]) < 1e-3, (nome, termo)


def test_formatacao_e_equacao() -> None:
    dados = anova.gerar_experimento("BBD", mdl.COEFS_PADRAO_BBD, 42, 3.0)
    res = anova.tabela_anova(dados, TODOS)
    tab = anova.formatar_tabela(res)
    assert list(tab.columns) == ["Fonte", "GL", "SQ (Aj.)", "QM (Aj.)", "Valor F", "Valor P"]
    fontes = [f.replace(" ", "") for f in tab["Fonte"]]
    assert fontes == ["Modelo", "Linear", "X1", "X2", "X3", "Quadrado", "X1*X1", "X2*X2", "X3*X3",
                      "Interações (2 fatores)", "X1*X2", "X1*X3", "X2*X3", "Erro",
                      "Falta de ajuste", "Erro puro", "Total"]
    assert not tab.apply(lambda c: c.str.contains(r"\.")).any().any()  # só vírgula decimal
    assert anova._fmt_p(0.0004) == "< 0,001" and anova._fmt_p(0.0123) == "0,012"
    assert anova.equacao({"Intercepto": 17.8, "X1": 34.5, "X2": -1.181}) == "Y = 17,8 + 34,5 X1 − 1,181 X2"
    # Grupos sem termos selecionados não aparecem.
    so_lin = anova.formatar_tabela(anova.tabela_anova(dados, ["X1", "X2"]))
    assert not any("Quadrado" in f or "Interações" in f for f in so_lin["Fonte"])


def test_casos_degenerados() -> None:
    dados = anova.gerar_experimento("CCD", mdl.COEFS_PADRAO_CCD, 42, 3.0, n_centro=1)
    res = anova.tabela_anova(dados, TODOS)  # sem réplicas: sem erro puro
    assert not res["erro_puro"] and "Erro puro" not in _linhas(res)
    anova.formatar_tabela(res)
    try:
        anova.tabela_anova(dados, [])
    except ValueError:
        pass
    else:
        raise AssertionError("deveria exigir ao menos um termo")


def test_r2() -> None:
    dados = anova.gerar_experimento("CCD", mdl.COEFS_PADRAO_CCD, 42, 3.0)
    res = anova.tabela_anova(dados, TODOS)
    assert 0 < res["r2pred"] <= res["r2aj"] <= res["r2"] <= 1


if __name__ == "__main__":
    for nome, fn in list(globals().items()):
        if nome.startswith("test_") and callable(fn):
            fn()
            print("ok", nome)
