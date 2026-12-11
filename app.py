"""Aplicação Streamlit principal — RDO Inteligente."""

from __future__ import annotations

import os
import pandas as pd
import streamlit as st

from src.charts import (
    grafico_curva_s_projecao,
    grafico_integracao_numerica,
    grafico_interpolacao,
    grafico_produtividade_clima,
)
from src.mock_data import (
    META_TOTAL_M2,
    PRAZO_PREVISTO_DIAS,
    SERVICO_OBRA,
    carregar_dados_iniciais,
    proximo_dia_util,
)
from src.numerical_methods import (
    calcular_ajuste_curvas,
    calcular_integracao_numerica,
    calcular_interpolacao_dia_oculto,
)
from src.rdo_parser import HAS_GOOGLE_GENAI, processar_relato_rdo

st.set_page_config(
    page_title="RDO Inteligente — IA & Cálculo Numérico",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inicializar_estado() -> None:
    if "rdo_df" not in st.session_state:
        st.session_state.rdo_df = carregar_dados_iniciais()
    if "ultimo_rdo_json" not in st.session_state:
        st.session_state.ultimo_rdo_json = None
    if "ultimo_rdo_meta" not in st.session_state:
        st.session_state.ultimo_rdo_meta = None
    if "relato_input" not in st.session_state:
        st.session_state.relato_input = (
            "Hoje teve sol, trabalhamos com 8 pedreiros, levantamos 42 metros quadrados "
            "de alvenaria e gastamos 650 kg de argamassa. Atraso de 1h na entrega de blocos."
        )


def _render_sidebar() -> tuple[bool, str]:
    with st.sidebar:
        st.header("⚙️ Configurações da Obra")
        st.markdown(
            f"**Serviço:** {SERVICO_OBRA}\n\n"
            f"**Meta Total:** {META_TOTAL_M2:,.0f} m²\n\n"
            f"**Prazo Previsto:** {PRAZO_PREVISTO_DIAS} dias úteis".replace(",", ".")
        )
        st.divider()

        st.subheader("🤖 Configuração da IA (Gemini)")
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        modo_demo = st.toggle(
            "Modo Demonstração (Sem API Key)",
            value=not bool(env_key),
            help="Ativa o parser local baseado em regex/regras para funcionar sem chave ou internet.",
        )

        api_key_input = ""
        if not modo_demo:
            if env_key:
                st.success("`GEMINI_API_KEY` detectada no ambiente.")
                api_key_input = env_key
            else:
                api_key_input = st.text_input(
                    "GEMINI_API_KEY (opcional)",
                    type="password",
                    help="Informe sua chave da API do Google Gemini ou ative o Modo Demonstração.",
                )
            if not HAS_GOOGLE_GENAI:
                st.warning("Pacote `google-genai` não encontrado; o parser local será usado como fallback.")
        else:
            st.info("Modo Demonstração ativo: extração via regras determinísticas locais.")

        st.divider()
        st.subheader("🗂️ Gerenciamento do Histórico")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("🔄 Restaurar 15 dias", use_container_width=True):
                st.session_state.rdo_df = carregar_dados_iniciais()
                st.session_state.ultimo_rdo_json = None
                st.session_state.ultimo_rdo_meta = None
                st.rerun()
        with col_r2:
            pode_desfazer = len(st.session_state.rdo_df) > 1
            if st.button("↩️ Desfazer último", disabled=not pode_desfazer, use_container_width=True):
                st.session_state.rdo_df = st.session_state.rdo_df.iloc[:-1].reset_index(drop=True)
                st.session_state.ultimo_rdo_json = None
                st.session_state.ultimo_rdo_meta = None
                st.rerun()

        st.caption(
            "Trabalho Acadêmico — Engenharia Civil & Cálculo Numérico\n"
            "Métodos: Trapézios, Simpson 1/3, Mínimos Quadrados, Spline Cúbica e Lagrange."
        )

    return modo_demo, api_key_input


def _render_kpis(df: pd.DataFrame, ajuste) -> None:
    total_produzido = float(df["Produção Diária (m²)"].sum())
    dias_decorridos = int(len(df))
    avanco_real_pct = (total_produzido / META_TOTAL_M2) * 100.0
    avanco_planejado_pct = min(100.0, (dias_decorridos / PRAZO_PREVISTO_DIAS) * 100.0)
    delta_avanco = avanco_real_pct - avanco_planejado_pct

    prod_media = float(df["Produção Diária (m²)"].mean())
    meta_diaria = META_TOTAL_M2 / PRAZO_PREVISTO_DIAS
    delta_prod = prod_media - meta_diaria

    dia_previsto = ajuste.dia_meta_linear
    if dia_previsto is not None:
        previsao_str = f"Dia {dia_previsto:.1f}"
        desvio_dias = dia_previsto - PRAZO_PREVISTO_DIAS
        if desvio_dias > 0.05:
            desvio_str = f"+{desvio_dias:.1f} dias"
            desvio_delta = f"Atraso ({ajuste.probabilidade_atraso_pct:.0f}% risco)"
            desvio_cor = "inverse"
        elif desvio_dias < -0.05:
            desvio_str = f"{desvio_dias:.1f} dias"
            desvio_delta = "Adiantado"
            desvio_cor = "normal"
        else:
            desvio_str = "0,0 dias"
            desvio_delta = "No prazo"
            desvio_cor = "off"
    else:
        previsao_str = "Indeterminado"
        desvio_str = "N/D"
        desvio_delta = "Taxa nula"
        desvio_cor = "off"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Avanço Físico (%)",
        value=f"{avanco_real_pct:.1f}%",
        delta=f"{delta_avanco:+.1f} p.p. vs. planejado ({total_produzido:.1f} m²)",
    )
    c2.metric(
        label="Produtividade Média",
        value=f"{prod_media:.2f} m²/dia",
        delta=f"{delta_prod:+.2f} m²/dia vs. meta ({meta_diaria:.0f})",
    )
    c3.metric(
        label="Previsão de Término (Mín. Quad.)",
        value=previsao_str,
        delta=f"Meta: {PRAZO_PREVISTO_DIAS} dias úteis",
        delta_color="off",
    )
    c4.metric(
        label="Desvio de Prazo",
        value=desvio_str,
        delta=desvio_delta,
        delta_color=desvio_cor,
    )


def _render_aba_rdo_ia(modo_demo: bool, api_key_input: str) -> None:
    st.subheader("📝 Registro Diário Automatizado a partir de Relato Livre")
    st.write(
        "Digite um relato informal de campo. O sistema extrai automaticamente os dados estruturados "
        "em **JSON** e incorpora o novo dia ao histórico da obra."
    )

    col_ex1, col_ex2, col_ex3 = st.columns(3)
    if col_ex1.button("☀️ Exemplo: Dia de Sol (Prompt)", use_container_width=True):
        st.session_state.relato_input = (
            "Hoje teve sol, trabalhamos com 8 pedreiros, levantamos 42 metros quadrados "
            "de alvenaria e gastamos 650 kg de argamassa. Atraso de 1h na entrega de blocos."
        )
        st.rerun()
    if col_ex2.button("🌧️ Exemplo: Dia de Chuva", use_container_width=True):
        st.session_state.relato_input = (
            "Chuva forte no período da manhã, atuamos com apenas 5 pedreiros em áreas cobertas. "
            "Produção de 19,5 m² e consumo de 305 kg de argamassa. Paralisação parcial da fachada."
        )
        st.rerun()
    if col_ex3.button("⛅ Exemplo: Dia Nublado Produtivo", use_container_width=True):
        st.session_state.relato_input = (
            "Tempo nublado o dia inteiro, equipe completa com 9 pedreiros. "
            "Assentamos 46,5 m² no 3º pavimento e consumimos 720 kg de argamassa. Sem intercorrências."
        )
        st.rerun()

    relato = st.text_area(
        "Relato do Engenheiro / Mestre de Obras:",
        key="relato_input",
        height=110,
        placeholder="Ex: Hoje teve sol, trabalhamos com 8 pedreiros, levantamos 42 m² e gastamos 650 kg de argamassa...",
    )

    if st.button("🚀 Extrair JSON com IA e Adicionar ao RDO", type="primary"):
        if not relato.strip():
            st.error("Por favor, digite um relato antes de processar.")
        else:
            resultado = processar_relato_rdo(
                relato=relato,
                usar_modo_demo=modo_demo,
                api_key=api_key_input,
            )
            df_atual = st.session_state.rdo_df
            novo_dia = int(df_atual["Dia"].max()) + 1 if not df_atual.empty else 1
            nova_data = proximo_dia_util(str(df_atual["Data"].iloc[-1])) if not df_atual.empty else "02/03/2026"

            nova_linha = {
                "Dia": novo_dia,
                "Data": nova_data,
                "Clima": resultado.clima,
                "Efetivo": resultado.efetivo,
                "Produção Diária (m²)": round(resultado.producao_m2, 2),
                "Consumo de Argamassa (kg)": round(resultado.argamassa_kg, 2),
                "Observações": resultado.observacoes,
            }

            st.session_state.rdo_df = pd.concat(
                [df_atual, pd.DataFrame([nova_linha])],
                ignore_index=True,
            )
            st.session_state.ultimo_rdo_json = {
                "Dia": novo_dia,
                "Data": nova_data,
                **resultado.to_json_dict(),
            }
            st.session_state.ultimo_rdo_meta = {
                "modo": resultado.modo_utilizado,
                "avisos": resultado.avisos,
            }
            st.rerun()

    if st.session_state.ultimo_rdo_json is not None:
        meta = st.session_state.ultimo_rdo_meta or {}
        st.success(f"Dia {st.session_state.ultimo_rdo_json['Dia']} adicionado ao histórico! ({meta.get('modo', '')})")
        for aviso in meta.get("avisos", []):
            st.warning(aviso)
        with st.expander("📄 JSON Estruturado Extraído do Último Relato", expanded=True):
            st.json(st.session_state.ultimo_rdo_json)

    st.divider()
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        st.subheader(f"📋 Histórico Consolidado do RDO ({len(st.session_state.rdo_df)} dias)")
    with col_t2:
        csv_bytes = st.session_state.rdo_df.to_csv(index=False, sep=";").encode("utf-8-sig")
        st.download_button(
            "⬇️ Exportar CSV",
            data=csv_bytes,
            file_name="historico_rdo_alvenaria.csv",
            mime="text/csv",
            use_container_width=True,
        )

    df_exibir = st.session_state.rdo_df.copy()
    df_exibir["Produção Acumulada (m²)"] = df_exibir["Produção Diária (m²)"].cumsum().round(2)
    st.dataframe(
        df_exibir,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Dia": st.column_config.NumberColumn(format="%d"),
            "Efetivo": st.column_config.NumberColumn("Efetivo (pedreiros)", format="%d"),
            "Produção Diária (m²)": st.column_config.NumberColumn(format="%.2f m²"),
            "Consumo de Argamassa (kg)": st.column_config.NumberColumn(format="%.1f kg"),
            "Produção Acumulada (m²)": st.column_config.NumberColumn(format="%.2f m²"),
        },
    )


def _render_aba_calculo_numerico(df: pd.DataFrame, ajuste) -> None:
    st.subheader("📈 Visão Geral: Curva S e Produtividade por Clima")

    col_g1, col_g2 = st.columns([1.25, 1.0])
    with col_g1:
        fig_s = grafico_curva_s_projecao(df, ajuste, META_TOTAL_M2, PRAZO_PREVISTO_DIAS)
        st.plotly_chart(fig_s, use_container_width=True)
    with col_g2:
        fig_clima = grafico_produtividade_clima(df, meta_diaria=META_TOTAL_M2 / PRAZO_PREVISTO_DIAS)
        st.plotly_chart(fig_clima, use_container_width=True)

    st.divider()

    # 1. INTEGRAÇÃO NUMÉRICA
    st.subheader("1️⃣ Integração Numérica: Regra dos Trapézios e Regra 1/3 de Simpson")
    res_int = calcular_integracao_numerica(df)

    with st.expander("📐 Fundamentação Matemática — Integração Numérica", expanded=True):
        st.markdown(
            "Modelando a taxa de produção diária como uma função contínua $p(t)$ (em $\\text{m}^2/\\text{dia}$) "
            "amostrada nos dias $t_0=1, t_1=2, \\dots, t_n=N$ com passo uniforme $h = 1\\text{ dia}$ ($n = N - 1$ subintervalos):"
        )
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            st.markdown("**Soma Discreta (Riemann):**")
            st.latex(r"S_{\text{disc}} = \sum_{i=0}^{n} p(t_i) \cdot \Delta t")
        with col_f2:
            st.markdown("**Regra dos Trapézios Composta:**")
            st.latex(r"I_T = \frac{h}{2}\left[p(t_0) + 2\sum_{k=1}^{n-1} p(t_k) + p(t_n)\right]")
        with col_f3:
            st.markdown("**Regra 1/3 de Simpson Composta:**")
            st.latex(r"I_S = \frac{h}{3}\left[p(t_0) + 4\sum_{k\text{ ímpar}} p(t_k) + 2\sum_{k\text{ par}} p(t_k) + p(t_n)\right]")

    m1, m2, m3 = st.columns(3)
    m1.metric("Soma Discreta (Acumulado Real)", f"{res_int.soma_discreta:.2f} m²", "N = %d dias" % len(df))
    m2.metric(
        "Integral (Regra dos Trapézios)",
        f"{res_int.integral_trapezios:.2f} m²",
        f"{res_int.diferenca_trap_vs_discreta:+.2f} m² ({res_int.erro_rel_trap_pct:.2f}%)",
        delta_color="off",
    )
    m3.metric(
        "Integral (Regra 1/3 de Simpson)",
        f"{res_int.integral_simpson:.2f} m²",
        f"{res_int.diferenca_simp_vs_discreta:+.2f} m² ({res_int.erro_rel_simp_pct:.2f}%)",
        delta_color="off",
    )

    st.info(
        f"**Análise Numérica:** {res_int.observacao_simpson} "
        f"Note que a integração contínua ocorre no intervalo $[1, {int(res_int.dias[-1])}]$ "
        f"(largura $N-1 = {len(df)-1}$ dias), enquanto a soma discreta contabiliza $N = {len(df)}$ "
        f"barras unitárias. Por construção, $S_{{\\text{{disc}}}} - I_T = \\frac{{p(t_0) + p(t_n)}}{{2}} = "
        f"{(res_int.producao_diaria[0] + res_int.producao_diaria[-1]) / 2:.2f}\\text{{ m}}^2$."
    )
    st.plotly_chart(grafico_integracao_numerica(res_int), use_container_width=True)

    st.divider()

    # 2. AJUSTE DE CURVAS (MÍNIMOS QUADRADOS)
    st.subheader("2️⃣ Ajuste de Curvas (Mínimos Quadrados): Regressão Linear e Grau 2")
    a1, a0 = ajuste.coef_linear
    b2, b1, b0 = ajuste.coef_quadratico

    with st.expander("📐 Fundamentação Matemática — Mínimos Quadrados", expanded=True):
        st.markdown(
            "Dado o histórico acumulado $(t_i, C_i)$, determinamos os coeficientes $\\mathbf{c}$ que minimizam "
            "a soma dos quadrados dos resíduos $\\sum [C_i - P(t_i)]^2$ resolvendo o sistema normal:"
        )
        st.latex(r"(\mathbf{A}^T \mathbf{A})\,\mathbf{c} = \mathbf{A}^T \mathbf{y}")
        col_eq1, col_eq2 = st.columns(2)
        with col_eq1:
            st.markdown("**Modelo Linear (Grau 1):**")
            st.latex(rf"P_1(t) = {a1:.4f}\,t {a0:+.4f}")
        with col_eq2:
            st.markdown("**Modelo Polinomial (Grau 2):**")
            st.latex(rf"P_2(t) = {b2:.4f}\,t^2 {b1:+.4f}\,t {b0:+.4f}")

    c_fit1, c_fit2, c_fit3 = st.columns(3)
    prev_lin_txt = f"Dia {ajuste.dia_meta_linear:.2f}" if ajuste.dia_meta_linear is not None else "N/D"
    atraso_lin_txt = f"{ajuste.atraso_linear_dias:+.2f} dias" if ajuste.atraso_linear_dias is not None else "N/D"
    c_fit1.metric("Previsão Linear (1.000 m²)", prev_lin_txt, f"Desvio: {atraso_lin_txt} | R² = {ajuste.r2_linear:.4f}", delta_color="off")

    prev_quad_txt = f"Dia {ajuste.dia_meta_quadratico:.2f}" if ajuste.dia_meta_quadratico is not None else "Não atinge meta"
    atraso_quad_txt = f"{ajuste.atraso_quadratico_dias:+.2f} dias" if ajuste.atraso_quadratico_dias is not None else "Estagnação"
    c_fit2.metric("Previsão Grau 2 (1.000 m²)", prev_quad_txt, f"Desvio: {atraso_quad_txt} | R² = {ajuste.r2_quadratico:.4f}", delta_color="off")

    taxa_nec_txt = f"{ajuste.taxa_necessaria_restante:.2f} m²/dia" if ajuste.taxa_necessaria_restante is not None else "Prazo esgotado"
    c_fit3.metric(
        "Probabilidade de Atraso (> 25 dias)",
        f"{ajuste.probabilidade_atraso_pct:.1f}%",
        f"Ritmo necessário restante: {taxa_nec_txt}",
        delta_color="off",
    )

    tabela_ajuste = pd.DataFrame(
        [
            {
                "Modelo": "Mínimos Quadrados Linear (Grau 1)",
                "R²": round(ajuste.r2_linear, 5),
                "RMSE (m²)": round(ajuste.rmse_linear, 2),
                "Dia Previsto (1.000 m²)": round(ajuste.dia_meta_linear, 2) if ajuste.dia_meta_linear else None,
                "Desvio vs. 25 dias": round(ajuste.atraso_linear_dias, 2) if ajuste.atraso_linear_dias is not None else None,
            },
            {
                "Modelo": "Mínimos Quadrados Polinomial (Grau 2)",
                "R²": round(ajuste.r2_quadratico, 5),
                "RMSE (m²)": round(ajuste.rmse_quadratico, 2),
                "Dia Previsto (1.000 m²)": round(ajuste.dia_meta_quadratico, 2) if ajuste.dia_meta_quadratico else None,
                "Desvio vs. 25 dias": round(ajuste.atraso_quadratico_dias, 2) if ajuste.atraso_quadratico_dias is not None else None,
            },
        ]
    )
    st.dataframe(tabela_ajuste, use_container_width=True, hide_index=True)

    st.divider()

    # 3. INTERPOLAÇÃO NUMÉRICA
    st.subheader("3️⃣ Interpolação Numérica: Simulação de 'Dia sem Medição'")
    with st.expander("📐 Fundamentação Matemática — Spline Cúbica e Polinômio de Lagrange", expanded=True):
        col_i1, col_i2 = st.columns(2)
        with col_i1:
            st.markdown("**Polinômio Interpolador de Lagrange:**")
            st.latex(r"L(t) = \sum_{i=0}^{k} y_i \prod_{\substack{j=0 \\ j \neq i}}^{k} \frac{t - t_j}{t_i - t_j}")
        with col_i2:
            st.markdown("**Spline Cúbica Natural ($C^2$ contínua):**")
            st.latex(r"S_i(t) = a_i + b_i(t - t_i) + c_i(t - t_i)^2 + d_i(t - t_i)^3")

    dias_disponiveis = [int(d) for d in df["Dia"].tolist()]
    dia_padrao = 7 if 7 in dias_disponiveis else dias_disponiveis[len(dias_disponiveis) // 2]

    col_sel1, col_sel2 = st.columns([1, 1])
    with col_sel1:
        dia_oculto = st.selectbox(
            "Selecione o dia para ocultar a medição real:",
            options=dias_disponiveis,
            index=dias_disponiveis.index(dia_padrao),
            format_func=lambda d: f"Dia {d} ({df.loc[df['Dia'] == d, 'Clima'].iloc[0]} — {df.loc[df['Dia'] == d, 'Data'].iloc[0]})",
        )
    with col_sel2:
        num_nos = st.slider(
            "Número de nós vizinhos para Lagrange Local:",
            min_value=2,
            max_value=min(6, max(2, len(dias_disponiveis) - 1)),
            value=min(4, max(2, len(dias_disponiveis) - 1)),
            help="Lagrange local evita oscilações de borda (Fenômeno de Runge) comuns em polinômios de grau muito alto.",
        )

    res_interp = calcular_interpolacao_dia_oculto(df, dia_oculto=dia_oculto, num_vizinhos_lagrange=num_nos)

    if res_interp.eh_extrapolacao:
        st.warning(
            f"O Dia {dia_oculto} está na extremidade da série: a reconstrução atua como **extrapolação**, "
            "onde erros costumam ser maiores do que em dias internos."
        )

    ci1, ci2, ci3 = st.columns(3)
    ci1.metric("Valor Real Ocultado", f"{res_interp.valor_real:.2f} m²", f"Dia {dia_oculto}")
    ci2.metric(
        "Estimativa — Spline Cúbica",
        f"{res_interp.estimativa_spline:.2f} m²",
        f"Erro Relativo: {res_interp.erro_rel_spline_pct:.2f}% (|{res_interp.erro_abs_spline:.2f}| m²)",
        delta_color="off",
    )
    ci3.metric(
        f"Estimativa — Lagrange ({len(res_interp.nos_lagrange_dias)} nós)",
        f"{res_interp.estimativa_lagrange_local:.2f} m²",
        f"Erro Relativo: {res_interp.erro_rel_lagrange_pct:.2f}% (|{res_interp.erro_abs_lagrange:.2f}| m²)",
        delta_color="off",
    )

    st.plotly_chart(grafico_interpolacao(res_interp), use_container_width=True)


def main() -> None:
    _inicializar_estado()
    modo_demo, api_key_input = _render_sidebar()

    st.title("🏗️ RDO Inteligente: Automação de Diário de Obra com IA e Análise Numérica")
    st.caption(
        f"Obra: **{SERVICO_OBRA}** | Meta: **{META_TOTAL_M2:,.0f} m²** em **{PRAZO_PREVISTO_DIAS} dias úteis**".replace(",", ".")
    )

    df = st.session_state.rdo_df
    ajuste = calcular_ajuste_curvas(df, meta_m2=META_TOTAL_M2, prazo_previsto=PRAZO_PREVISTO_DIAS)

    _render_kpis(df, ajuste)
    st.markdown("")

    aba1, aba2 = st.tabs(
        [
            "🤖 Aba 1 — Automação de RDO com IA",
            "🧮 Aba 2 — Cálculo Numérico e Previsão de Obra",
        ]
    )

    with aba1:
        _render_aba_rdo_ia(modo_demo, api_key_input)

    with aba2:
        _render_aba_calculo_numerico(df, ajuste)


if __name__ == "__main__":
    main()
