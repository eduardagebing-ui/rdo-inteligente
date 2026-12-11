# RDO Inteligente: Automação de Diário de Obra com IA e Análise Numérica

Aplicação web acadêmica desenvolvida em **Python** (Streamlit, Pandas, NumPy, SciPy e Plotly) para integrar **Engenharia Civil** (acompanhamento físico de obra via Relatório Diário de Obra — RDO), **Inteligência Artificial Generativa** (Google Gemini) e **Métodos de Cálculo Numérico**.

---

## 🎯 Cenário da Obra (Dados Iniciais)

- **Serviço:** Execução de Alvenaria Estrutural
- **Meta Total:** 1.000 m²
- **Prazo Previsto:** 25 dias úteis (ritmo planejado médio de 40,0 m²/dia)
- **Histórico Inicial:** 15 dias úteis pré-carregados com variações realistas de clima (`Sol`, `Nublado`, `Chuva`), efetivo (pedreiros), produção diária (m²), consumo de argamassa (kg) e observações de campo.

---

## 🗂️ Estrutura do Projeto

```text
rdo-inteligente/
├── app.py                      # Aplicação principal Streamlit (KPIs, Aba 1 e Aba 2)
├── requirements.txt            # Dependências do projeto
├── README.md                   # Documentação e fundamentação matemática
├── src/
│   ├── __init__.py
│   ├── mock_data.py            # Dados iniciais (15 dias) e utilitários de calendário
│   ├── rdo_parser.py           # Extração via Google Gemini (google-genai) + Fallback Regex
│   ├── numerical_methods.py    # Integração, Mínimos Quadrados e Interpolação Numérica
│   └── charts.py               # Gráficos interativos em Plotly
└── tests/
    └── test_rdo.py             # Testes unitários dos métodos numéricos e do parser
```

---

## 🚀 Como Executar

1. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Opcional) Configure a chave da API do Google Gemini:**
   - No PowerShell (Windows):
     ```powershell
     $env:GEMINI_API_KEY="sua-chave-aqui"
     ```
   - No Linux/macOS:
     ```bash
     export GEMINI_API_KEY="sua-chave-aqui"
     ```
   > **Sem chave ou sem internet?** Basta manter ativado o **"Modo Demonstração (Sem API Key)"** na barra lateral. O sistema usa automaticamente um parser determinístico (regex e regras técnicas) para extrair os campos em JSON.

3. **Inicie a aplicação:**
   ```bash
   streamlit run app.py
   ```

4. **(Opcional) Execute os testes unitários:**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## 📐 Fundamentação Matemática (Guia para Apresentação)

### 1. Integração Numérica — Regra dos Trapézios e Regra 1/3 de Simpson

Considere a produção diária $p(t)$ ($\text{m}^2/\text{dia}$) amostrada nos dias $t_0 = 1, t_1 = 2, \dots, t_n = N$ com passo uniforme $h = 1\text{ dia}$ ($n = N - 1$ subintervalos). O volume total produzido no intervalo contínuo $[t_0, t_n]$ é dado pela integral definida:

$$V = \int_{t_0}^{t_n} p(t)\,dt$$

#### a) Regra dos Trapézios Composta
Aproxima $p(t)$ em cada subintervalo $[t_k, t_{k+1}]$ por um polinômio de grau 1 (reta secante), com erro global da ordem de $\mathcal{O}(h^2)$:

$$I_T = \frac{h}{2}\left[p(t_0) + 2\sum_{k=1}^{n-1} p(t_k) + p(t_n)\right]$$

#### b) Regra 1/3 de Simpson Composta
Aproxima $p(t)$ a cada dois subintervalos por uma parábola (polinômio de grau 2), atingindo erro global de ordem $\mathcal{O}(h^4)$ quando $n$ é par:

$$I_S = \frac{h}{3}\left[p(t_0) + 4\sum_{\substack{k=1 \\ k\text{ ímpar}}}^{n-1} p(t_k) + 2\sum_{\substack{k=2 \\ k\text{ par}}}^{n-2} p(t_k) + p(t_n)\right]$$

*(Caso o usuário adicione novos dias e $n$ se torne ímpar, a aplicação combina automaticamente a Regra 1/3 de Simpson nos primeiros $n - 3$ subintervalos com a Regra 3/8 de Simpson nos últimos 3 subintervalos, preservando a ordem $\mathcal{O}(h^4)$.)*

#### Por que a integral numérica difere da soma discreta?
- A **soma discreta** $S_{\text{disc}} = \sum_{i=0}^{n} p(t_i)$ soma $N$ barras de largura unitária (intervalo efetivo de $N$ dias).
- A **integração sobre os pontos tabelados** $[1, N]$ percorre $N - 1$ subintervalos. Para $h = 1$, a relação exata com a Regra dos Trapézios é:
  $$S_{\text{disc}} - I_T = \frac{p(t_0) + p(t_n)}{2}$$

---

### 2. Ajuste de Curvas — Método dos Mínimos Quadrados

Sobre a série de produção acumulada $C_i = \sum_{j=1}^{i} p_j$ nos instantes $t_i$, ajustamos funções polinomiais $P_m(t)$ que minimizam a soma dos quadrados dos resíduos:

$$E(\mathbf{c}) = \sum_{i=1}^{N} \left[C_i - P_m(t_i)\right]^2$$

Derivando $E$ em relação aos coeficientes $\mathbf{c}$ e igualando a zero, obtém-se o **Sistema Normal**:

$$(\mathbf{A}^T \mathbf{A})\,\mathbf{c} = \mathbf{A}^T \mathbf{y}$$

onde $\mathbf{A}$ é a matriz de Vandermonde construída com os dias $t_i$:

- **Regressão Linear ($m = 1$):**
  $$P_1(t) = a_1 t + a_0 \implies t_{\text{meta}} = \frac{1000 - a_0}{a_1}$$
  O coeficiente $a_1$ representa a velocidade média de avanço da obra ($\text{m}^2/\text{dia}$).

- **Regressão Polinomial de Grau 2 ($m = 2$):**
  $$P_2(t) = b_2 t^2 + b_1 t + b_0$$
  O dia previsto $t_{\text{meta}}$ é obtido pela fórmula quadrática resolvendo $b_2 t^2 + b_1 t + (b_0 - 1000) = 0$ no ramo crescente da curva.

- **Qualidade do Ajuste e Risco de Atraso:**
  Avaliamos $R^2 = 1 - \frac{\sum (C_i - \hat{C}_i)^2}{\sum (C_i - \bar{C})^2}$ e $\text{RMSE} = \sqrt{\frac{1}{N}\sum (C_i - \hat{C}_i)^2}$. Também calculamos o **desvio de prazo** ($t_{\text{meta}} - 25$) e a **probabilidade estatística de atraso** via distribuição $t$-Student comparando a taxa necessária restante $r_{\text{nec}} = \frac{1000 - C_N}{25 - N}$ com a produtividade média observada.

---

### 3. Interpolação Numérica — Spline Cúbica e Polinômio de Lagrange

Para simular a perda de medição em um dia $t^*$ ("dia sem medição"), removemos o ponto $(t^*, p(t^*))$ e reconstruímos o valor estimado $\hat{p}(t^*)$ a partir dos dados restantes:

#### a) Polinômio Interpolador de Lagrange (Local)
Dado um conjunto de $k + 1$ pontos vizinhos $(t_0, y_0), \dots, (t_k, y_k)$ próximos ao dia oculto:

$$L(t) = \sum_{i=0}^{k} y_i\,\ell_i(t), \qquad \ell_i(t) = \prod_{\substack{j=0 \\ j \neq i}}^{k} \frac{t - t_j}{t_i - t_j}$$

Utiliza-se vizinhança local (por padrão 4 nós, grau 3) para evitar oscilações espúrias nas extremidades (**Fenômeno de Runge**) que ocorrem em polinômios globais de grau elevado.

#### b) Spline Cúbica Natural
Constrói um polinômio cúbico por partes $S_i(t)$ em cada subintervalo $[t_i, t_{i+1}]$:

$$S_i(t) = a_i + b_i(t - t_i) + c_i(t - t_i)^2 + d_i(t - t_i)^3$$

impondo continuidade de $S(t)$, $S'(t)$ e $S''(t)$ nos nós internos e condições naturais $S''(t_0) = S''(t_n) = 0$ nas extremidades.

#### c) Erro Relativo Percentual
$$\varepsilon_{\text{rel}}(\%) = \frac{|\hat{p}(t^*) - p_{\text{real}}(t^*)|}{p_{\text{real}}(t^*)} \times 100\%$$
