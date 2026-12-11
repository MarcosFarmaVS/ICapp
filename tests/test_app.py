"""Testes do app. Execute com:  python tests/test_app.py  (ou pytest)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import models as mdl  # noqa: E402
import plots  # noqa: E402
import simulation as sim  # noqa: E402

PARAMS = dict(n=2000, medias=(0, 0, 0), dps=(0.5, 0.5, 0.5), seed=1, truncar=False, limites=(-1.0, 1.0))


def test_coeficientes_iguais_d_zero() -> None:
    """Com coeficientes iguais nos dois modelos, D = 0 em todas as amostras."""
    df = sim.simular(**PARAMS, coefs1=mdl.COEFS_PADRAO_CCD, coefs2=dict(mdl.COEFS_PADRAO_CCD))
    assert np.all(df["D"] == 0)
    assert df["D"].std() == 0
    assert sim.teste_t_pareado(df["Y1"], df["Y2"])["p"] is None  # teste indefinido, tratado
    assert sim.ic_media(df["D"].to_numpy())[0] == 0
    ba = sim.bland_altman(df["Y1"], df["Y2"])
    assert ba == {"vies": 0.0, "inferior": 0.0, "superior": 0.0}
    # Os gráficos também devem funcionar com D = 0.
    plots.figuras_superficie("X1-X2", (-1, 1), 0.0, mdl.COEFS_PADRAO_CCD, mdl.COEFS_PADRAO_CCD)
    plots.dispersao_d_vs_x(df)


def test_modelo_ponto_conhecido() -> None:
    """Confere o modelo com um cálculo manual em (1, 2, 3)."""
    c = {"0": 1, "1": 2, "2": 3, "3": 4, "11": 5, "22": 6, "33": 7, "12": 8, "13": 9, "23": 10}
    esperado = 1 + 2 * 1 + 3 * 2 + 4 * 3 + 5 * 1 + 6 * 4 + 7 * 9 + 8 * 2 + 9 * 3 + 10 * 6
    assert mdl.modelo_quadratico(1, 2, 3, c) == esperado
    v = mdl.modelo_quadratico(np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([3.0, 0.0]), c)
    assert v.shape == (2,) and v[0] == esperado and v[1] == 1


def test_truncamento_e_seed() -> None:
    """Truncamento respeita os limites e a mesma seed reproduz os resultados."""
    p = {**PARAMS, "truncar": True, "dps": (1.0, 1.0, 1.0)}
    a = sim.gerar_amostras(p["n"], p["medias"], p["dps"], p["seed"], True, (-1, 1))
    b = sim.gerar_amostras(p["n"], p["medias"], p["dps"], p["seed"], True, (-1, 1))
    assert a.equals(b)
    assert a.to_numpy().min() >= -1 and a.to_numpy().max() <= 1
    c = sim.gerar_amostras(p["n"], p["medias"], p["dps"], 2, True, (-1, 1))
    assert not a.equals(c)


def test_modelos_diferentes() -> None:
    """Com modelos diferentes, D ≠ 0 e estatísticas/faixas/gráficos funcionam."""
    df = sim.simular(**PARAMS, coefs1=mdl.COEFS_PADRAO_CCD, coefs2=mdl.COEFS_PADRAO_BBD)
    assert np.allclose(df["D"], df["Y1"] - df["Y2"]) and df["D"].abs().max() > 0
    assert sim.teste_t_pareado(df["Y1"], df["Y2"])["p"] is not None
    est = sim.estatisticas_descritivas(df)
    assert list(est.index) == ["Y1", "Y2", "D"] and est.shape[1] == 6
    tab = sim.analise_por_faixas(df, "X1", [-0.5, 0.5], delta=1.0)
    assert tab["n"].sum() == len(df) and len(tab) == 3
    assert {"Prop. |D| ≤ δ", "IC95% inf", "P2,5% (D)"} <= set(tab.columns)
    tabs = {f: sim.analise_por_faixas(df, f, [-0.5, 0.5]) for f in sim.FATORES}
    plots.forest_plot(tabs, 1.0)
    plots.bland_altman_fig(df["Y1"], df["Y2"])
    plots.histograma_d(df["D"].to_numpy(), 0.0, (-1.0, 1.0), df["Y1"].to_numpy(), df["Y2"].to_numpy())
    for tipo in ("Contorno", "Superfície 3D"):
        for par in plots.PARES:
            plots.figuras_superficie(par, (-1, 1), 0.0, mdl.COEFS_PADRAO_CCD, mdl.COEFS_PADRAO_BBD, tipo,
                                     df_pontos=df, tolerancia=0.1)


def test_csv_ida_e_volta() -> None:
    """Exportar e importar CSV preserva os coeficientes; CSV inválido gera erro claro."""
    c1, c2 = mdl.importar_csv(mdl.exportar_csv(mdl.COEFS_PADRAO_CCD, mdl.COEFS_PADRAO_BBD))
    assert c1 == mdl.COEFS_PADRAO_CCD and c2 == mdl.COEFS_PADRAO_BBD
    try:
        mdl.importar_csv("termo,CCD\n0,1\n")
    except ValueError:
        pass
    else:
        raise AssertionError("CSV inválido deveria gerar ValueError")


def test_conversao_unidades() -> None:
    """Conversão real ↔ codificada é inversa."""
    z = mdl.real_para_codificado(30.0, 20.0, 5.0)
    assert z == 2.0 and mdl.codificado_para_real(z, 20.0, 5.0) == 30.0


def test_app_streamlit() -> None:
    """O app roda sem exceções (padrão e com coeficientes iguais nos dois modelos)."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]

    # Coeficientes iguais → D = 0 (o app exibe o aviso correspondente).
    at.session_state["coefs2_df"] = at.session_state["coefs1_df"].copy()
    at.session_state["versao"] += 1
    at.run()
    assert not at.exception, at.exception
    assert any("D = 0" in i.value for i in at.info), [i.value for i in at.info]


if __name__ == "__main__":
    testes = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in testes:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(testes)} testes passaram.")
