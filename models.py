"""Definição e avaliação dos modelos quadráticos (superfície de resposta) de 3 fatores.

Todos os fatores X1, X2 e X3 são tratados em unidades codificadas. Este módulo
também traz utilitários para importar/exportar coeficientes (CSV) e converter
unidades reais em codificadas.
"""
from __future__ import annotations

import io
from typing import Mapping

import numpy as np
import pandas as pd

# Termos do modelo quadrático completo de 3 fatores (sufixo dos coeficientes).
TERMOS: list[str] = ["0", "1", "2", "3", "11", "22", "33", "12", "13", "23"]

# Descrição legível de cada termo.
DESCRICAO: dict[str, str] = {
    "0": "Intercepto",
    "1": "X1",
    "2": "X2",
    "3": "X3",
    "11": "X1²",
    "22": "X2²",
    "33": "X3²",
    "12": "X1·X2",
    "13": "X1·X3",
    "23": "X2·X3",
}

# α rotacional do CCD para 3 fatores: (2^k)^(1/4) = 8^(1/4) = 2^(3/4) ≈ 1,682.
ALFA_CCD_ROTACIONAL: float = 2 ** (3 / 4)

# Coeficientes de exemplo (valores plausíveis, levemente diferentes entre si).
COEFS_PADRAO_CCD: dict[str, float] = {
    "0": 50.0, "1": 4.0, "2": -3.0, "3": 2.5,
    "11": -5.0, "22": -4.0, "33": -3.0,
    "12": 1.5, "13": -1.0, "23": 0.8,
}
COEFS_PADRAO_BBD: dict[str, float] = {
    "0": 49.0, "1": 4.4, "2": -2.6, "3": 2.2,
    "11": -4.6, "22": -4.3, "33": -3.4,
    "12": 1.2, "13": -0.7, "23": 1.0,
}


def modelo_quadratico(
    x1: np.ndarray | float,
    x2: np.ndarray | float,
    x3: np.ndarray | float,
    coefs: Mapping[str, float],
) -> np.ndarray:
    """Avalia o modelo quadrático completo de 3 fatores (vetorizado com numpy).

    Y = c0 + c1·X1 + c2·X2 + c3·X3 + c11·X1² + c22·X2² + c33·X3²
        + c12·X1·X2 + c13·X1·X3 + c23·X2·X3

    Args:
        x1, x2, x3: escalares, vetores ou malhas (broadcast entre si).
        coefs: dicionário {termo: valor}, com chaves de ``TERMOS``.
            Termos ausentes são considerados 0.

    Returns:
        Array com o valor de Y, no formato do broadcast de x1, x2 e x3.
    """
    c = {t: float(coefs.get(t, 0.0)) for t in TERMOS}
    x1, x2, x3 = np.asarray(x1, float), np.asarray(x2, float), np.asarray(x3, float)
    return (
        c["0"]
        + c["1"] * x1 + c["2"] * x2 + c["3"] * x3
        + c["11"] * x1**2 + c["22"] * x2**2 + c["33"] * x3**2
        + c["12"] * x1 * x2 + c["13"] * x1 * x3 + c["23"] * x2 * x3
    )


def prefixo(modelo: int) -> str:
    """Prefixo dos coeficientes: 'a' para o Modelo 1 (CCD), 'b' para o Modelo 2 (BBD)."""
    return "a" if modelo == 1 else "b"


def coefs_para_df(coefs: Mapping[str, float], modelo: int = 1) -> pd.DataFrame:
    """Converte um dicionário de coeficientes em tabela (termo, descricao, valor)."""
    p = prefixo(modelo)
    return pd.DataFrame(
        {
            "termo": [f"{p}{t}" for t in TERMOS],
            "descricao": [DESCRICAO[t] for t in TERMOS],
            "valor": [float(coefs.get(t, 0.0)) for t in TERMOS],
        }
    )


def df_para_coefs(df: pd.DataFrame) -> dict[str, float]:
    """Converte a tabela (na ordem de ``TERMOS``) de volta para dicionário.

    Raises:
        ValueError: se a tabela não tiver 10 linhas ou houver valores inválidos.
    """
    if len(df) != len(TERMOS):
        raise ValueError(f"A tabela deve ter {len(TERMOS)} linhas, mas tem {len(df)}.")
    valores = pd.to_numeric(df["valor"], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(valores)):
        raise ValueError("Todos os coeficientes devem ser números finitos.")
    return dict(zip(TERMOS, valores.tolist()))


def exportar_csv(coefs1: Mapping[str, float], coefs2: Mapping[str, float]) -> str:
    """Exporta os coeficientes dos dois modelos em um CSV (colunas: termo, CCD, BBD)."""
    df = pd.DataFrame(
        {
            "termo": TERMOS,
            "CCD": [float(coefs1.get(t, 0.0)) for t in TERMOS],
            "BBD": [float(coefs2.get(t, 0.0)) for t in TERMOS],
        }
    )
    return df.to_csv(index=False)


def importar_csv(conteudo: bytes | str) -> tuple[dict[str, float], dict[str, float]]:
    """Importa os coeficientes de um CSV com colunas ``termo, CCD, BBD``.

    A coluna ``termo`` aceita o sufixo (``11``) ou o nome completo (``a11``/``b11``).

    Raises:
        ValueError: se o arquivo for inválido (colunas ausentes, termos faltando
            ou valores não numéricos).
    """
    texto = conteudo.decode("utf-8-sig") if isinstance(conteudo, bytes) else conteudo
    try:
        df = pd.read_csv(io.StringIO(texto), dtype={"termo": str})
    except Exception as exc:  # noqa: BLE001 - erro de leitura vira mensagem clara
        raise ValueError(f"Não foi possível ler o CSV: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    faltando = {"termo", "CCD", "BBD"} - set(df.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(faltando)}. Esperado: termo, CCD, BBD.")

    # Normaliza "a11"/"b11" -> "11".
    df["termo"] = df["termo"].astype(str).str.strip().str.lstrip("abAB")
    df = df.set_index("termo")
    ausentes = [t for t in TERMOS if t not in df.index]
    if ausentes:
        raise ValueError(f"Termos ausentes no CSV: {ausentes}.")

    resultado = []
    for col in ("CCD", "BBD"):
        valores = pd.to_numeric(df.loc[TERMOS, col], errors="coerce")
        if not np.all(np.isfinite(valores.to_numpy(float))):
            raise ValueError(f"A coluna {col} contém valores não numéricos.")
        resultado.append(dict(zip(TERMOS, valores.astype(float).tolist())))
    return resultado[0], resultado[1]


def real_para_codificado(
    x: np.ndarray | float, centro: float, semi_amplitude: float
) -> np.ndarray:
    """Converte unidades reais em codificadas: (x - centro) / semi_amplitude."""
    if semi_amplitude == 0:
        raise ValueError("A semi-amplitude não pode ser zero.")
    return (np.asarray(x, float) - centro) / semi_amplitude


def codificado_para_real(
    z: np.ndarray | float, centro: float, semi_amplitude: float
) -> np.ndarray:
    """Converte unidades codificadas em reais: centro + z * semi_amplitude."""
    return centro + np.asarray(z, float) * semi_amplitude
