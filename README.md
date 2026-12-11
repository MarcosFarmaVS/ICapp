# Comparação de modelos quadráticos (CCD × BBD) por Monte Carlo

App em Python + Streamlit que compara dois modelos de regressão quadrática
(superfície de resposta) de 3 fatores — **Modelo 1 (CCD)** e **Modelo 2 (BBD)** —
por simulação Monte Carlo. Inclui também uma aba de **ANOVA**, que simula um
experimento com ruído para cada delineamento, ajusta o modelo por mínimos
quadrados e monta a tabela de análise de variância.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Interface Streamlit (barra lateral + abas) |
| `models.py` | Modelo quadrático vetorizado, importação/exportação CSV, conversão real ↔ codificado |
| `simulation.py` | Amostragem Monte Carlo, estatísticas, IC, teste t pareado, análise por faixas |
| `plots.py` | Gráficos Plotly (contorno/superfície, histogramas, forest plot, Bland-Altman) |
| `anova.py` | Aba ANOVA: delineamentos CCD/BBD, ensaios simulados, ajuste OLS e tabela ANOVA |
| `requirements.txt` | Dependências |
| `tests/test_app.py` | Testes do app (inclui: coeficientes iguais ⇒ D = 0) |
| `tests/test_anova.py` | Testes da ANOVA (inclui comparação com `statsmodels`) |

## Instalação e execução

Requer Python 3.10 ou superior.

```powershell
git clone https://github.com/MarcosFarmaVS/ICapp.git
cd ICapp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

No Linux/macOS, ative o ambiente com `source .venv/bin/activate`.

O app abre em <https://montecarloappic.streamlit.app>.

## Testes

```powershell
python tests/test_app.py
python tests/test_anova.py
```

Os testes também podem ser executados com `pytest`, se estiver instalado.

## Como usar

1. **Barra lateral**: edite os 10 coeficientes de cada modelo (ou importe/exporte um CSV com
   colunas `termo, CCD, BBD`) e configure a simulação (N, semente, média e DP de cada fator,
   truncamento à região experimental [−1, 1] ou [−α, α]).
2. **Coeficientes**: equações, comparação dos coeficientes e conversão entre unidades reais e codificadas.
3. **Simulação**: estatísticas de Y1, Y2 e D = Y1 − Y2, IC 95% da média de D, teste t pareado e download dos dados.
4. **Superfícies**: contorno ou superfície 3D de Y1, Y2 (mesma escala de cores) e D (escala divergente em 0).
5. **Diferenças**: histograma de D, análise por faixas (forest plot), D × X, Bland-Altman e equivalência (±δ).
6. **ANOVA**: escolha α, o número de pontos centrais de cada delineamento e o CV (%) do ruído, e
   marque os termos de cada modelo. A aba mostra os ensaios simulados (com download em CSV), a
   tabela ANOVA (com falta de ajuste e erro puro quando há réplicas), a equação de regressão e
   R², R² ajustado e R² predito.

> **Atenção:** os dois modelos precisam estar na **mesma escala de codificação**
> (CCD: pontos axiais em ±α; BBD: níveis −1, 0, +1). Fora da região experimental os modelos
> são extrapolações — use a opção de truncamento.
