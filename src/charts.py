"""Gráficos interativos com Plotly para o RDO Inteligente."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.numerical_methods import (
    ResultadoAjusteCurvas,
    ResultadoIntegracao,
    ResultadoInterpolacao,
)

CORES_CLIMA = {
    "Sol": "#F59E0B",
    "Nublado": "#64748B",
    "Chuva": "#2563EB",
}


def grafico_curva_s_projecao(
    df: pd.DataFrame,
    ajuste: ResultadoAjusteCurvas,
    meta_m2: float = 1000.0,
    prazo_previsto: int = 25,
) -> go.Figure:
    """Curva S Planejada vs. Real vs. Projeções por Mínimos Quadrados (Linear e Grau 2)."""
    dias_reais = ajuste.dias
    acum_real = ajuste.producao_acumulada
    ultimo_dia = int(dias_reais[-1])

    # Define horizonte máximo da projeção para visualização limpa
    candidatos_fim = [prazo_previsto + 3, ultimo_dia + 5]
    if ajuste.dia_meta_linear is not None and 0 < ajuste.dia_meta_linear < 60:
        candidatos_fim.append(int(np.ceil(ajuste.dia_meta_linear)) + 2)
    if ajuste.dia_meta_quadratico is not None and 0 < ajuste.dia_meta_quadratico < 60:
        candidatos_fim.append(int(np.ceil(ajuste.dia_meta_quadratico)) + 2)
    dia_fim_proj = max(candidatos_fim)

    t_planejado = np.arange(0, prazo_previsto + 1, dtype=float)
    y_planejado = (meta_m2 / prazo_previsto) * t_planejado

    t_proj = np.linspace(1.0, float(dia_fim_proj), 120)
    a1, a0 = ajuste.coef_linear
    y_proj_lin = a1 * t_proj + a0

    b2, b1, b0 = ajuste.coef_quadratico
    y_proj_quad = b2 * (t_proj ** 2) + b1 * t_proj + b0

    fig = go.Figure()

    # Curva S Planejada
    fig.add_trace(
        go.Scatter(
            x=t_planejado,
            y=y_planejado,
            mode="lines",
            name="Curva Planejada (Meta Linear)",
            line=dict(color="#10B981", width=2.5, dash="dash"),
            hovertemplate="Dia %{x:.0f}<br>Planejado: %{y:.1f} m²<extra></extra>",
        )
    )

    # Curva S Real
    dias_plot_real = np.insert(dias_reais, 0, 0.0)
    acum_plot_real = np.insert(acum_real, 0, 0.0)
    fig.add_trace(
        go.Scatter(
            x=dias_plot_real,
            y=acum_plot_real,
            mode="lines+markers",
            name="Curva S Real (Acumulado)",
            line=dict(color="#1E3A8A", width=3.5),
            marker=dict(size=7, color="#1E3A8A"),
            hovertemplate="Dia %{x:.0f}<br>Real Acumulado: %{y:.1f} m²<extra></extra>",
        )
    )

    # Projeção Linear (Mínimos Quadrados)
    fig.add_trace(
        go.Scatter(
            x=t_proj,
            y=y_proj_lin,
            mode="lines",
            name=f"Mín. Quadrados Linear (R² = {ajuste.r2_linear:.4f})",
            line=dict(color="#EA580C", width=2.5, dash="dot"),
            hovertemplate="Dia %{x:.1f}<br>Projeção Linear: %{y:.1f} m²<extra></extra>",
        )
    )

    # Projeção Quadrática (Mínimos Quadrados Grau 2)
    fig.add_trace(
        go.Scatter(
            x=t_proj,
            y=y_proj_quad,
            mode="lines",
            name=f"Mín. Quadrados Grau 2 (R² = {ajuste.r2_quadratico:.4f})",
            line=dict(color="#7C3AED", width=2.5, dash="dashdot"),
            hovertemplate="Dia %{x:.1f}<br>Projeção Grau 2: %{y:.1f} m²<extra></extra>",
        )
    )

    # Linhas de referência da meta e do prazo
    fig.add_hline(
        y=meta_m2,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text=f"Meta: {meta_m2:,.0f} m²".replace(",", "."),
        annotation_position="top left",
    )
    fig.add_vline(
        x=prazo_previsto,
        line_dash="dash",
        line_color="#6B7280",
        annotation_text=f"Prazo Previsto: Dia {prazo_previsto}",
        annotation_position="top right",
    )

    # Marcações dos pontos previstos de conclusão
    if ajuste.dia_meta_linear is not None and 0 < ajuste.dia_meta_linear <= dia_fim_proj:
        fig.add_trace(
            go.Scatter(
                x=[ajuste.dia_meta_linear],
                y=[meta_m2],
                mode="markers+text",
                name="Conclusão Prevista (Linear)",
                marker=dict(size=11, color="#EA580C", symbol="diamond"),
                text=[f"Dia {ajuste.dia_meta_linear:.1f}"],
                textposition="bottom right",
                hovertemplate="Conclusão Linear: Dia %{x:.2f}<extra></extra>",
            )
        )

    if ajuste.dia_meta_quadratico is not None and 0 < ajuste.dia_meta_quadratico <= dia_fim_proj:
        fig.add_trace(
            go.Scatter(
                x=[ajuste.dia_meta_quadratico],
                y=[meta_m2],
                mode="markers+text",
                name="Conclusão Prevista (Grau 2)",
                marker=dict(size=11, color="#7C3AED", symbol="star"),
                text=[f"Dia {ajuste.dia_meta_quadratico:.1f}"],
                textposition="top left",
                hovertemplate="Conclusão Grau 2: Dia %{x:.2f}<extra></extra>",
            )
        )

    fig.update_layout(
        title="Curva S: Planejado vs. Real vs. Projeção por Mínimos Quadrados",
        xaxis_title="Dias Úteis de Obra",
        yaxis_title="Produção Acumulada (m²)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=460,
        margin=dict(l=40, r=20, t=80, b=40),
        template="plotly_white",
    )
    return fig


def grafico_produtividade_clima(
    df: pd.DataFrame,
    meta_diaria: float = 40.0,
) -> go.Figure:
    """Gráfico de barras de produtividade diária colorido pela condição climática."""
    fig = go.Figure()

    for clima, cor in CORES_CLIMA.items():
        df_clima = df[df["Clima"] == clima]
        if df_clima.empty:
            continue

        prod_por_pedreiro = df_clima["Produção Diária (m²)"] / df_clima["Efetivo"].replace(0, np.nan)
        customdata = np.stack(
            [
                df_clima["Data"],
                df_clima["Efetivo"],
                df_clima["Consumo de Argamassa (kg)"],
                prod_por_pedreiro.fillna(0.0),
                df_clima["Observações"],
            ],
            axis=-1,
        )

        fig.add_trace(
            go.Bar(
                x=df_clima["Dia"],
                y=df_clima["Produção Diária (m²)"],
                name=clima,
                marker_color=cor,
                customdata=customdata,
                hovertemplate=(
                    "<b>Dia %{x}</b> (%{customdata[0]})<br>"
                    "Clima: " + clima + "<br>"
                    "Produção: %{y:.1f} m²<br>"
                    "Efetivo: %{customdata[1]} pedreiros (%{customdata[3]:.2f} m²/pedreiro)<br>"
                    "Argamassa: %{customdata[2]:.0f} kg<br>"
                    "Obs: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    fig.add_hline(
        y=meta_diaria,
        line_dash="dash",
        line_color="#111827",
        annotation_text=f"Ritmo Planejado: {meta_diaria:.1f} m²/dia",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Produtividade Diária por Condição Climática",
        xaxis_title="Dia de Obra",
        yaxis_title="Produção Diária (m²/dia)",
        xaxis=dict(dtick=1),
        barmode="relative",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=420,
        margin=dict(l=40, r=20, t=70, b=40),
        template="plotly_white",
    )
    return fig


def grafico_integracao_numerica(res: ResultadoIntegracao) -> go.Figure:
    """Compara a curva acumulada discreta com a integração numérica (Trapézios e Simpson)."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=res.dias,
            y=res.curva_discreta_acumulada,
            mode="lines+markers",
            name=f"Soma Discreta ({res.soma_discreta:.2f} m²)",
            line=dict(color="#1E3A8A", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res.dias,
            y=res.curva_trapezios_acumulada,
            mode="lines+markers",
            name=f"Regra dos Trapézios ({res.integral_trapezios:.2f} m²)",
            line=dict(color="#0D9488", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res.dias,
            y=res.curva_simpson_acumulada,
            mode="lines+markers",
            name=f"Regra 1/3 de Simpson ({res.integral_simpson:.2f} m²)",
            line=dict(color="#D97706", width=2.5, dash="dot"),
        )
    )

    fig.update_layout(
        title="Integração da Taxa de Produção f(t) ao Longo dos Dias [1, N]",
        xaxis_title="Dia",
        yaxis_title="Volume Acumulado (m²)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=390,
        margin=dict(l=40, r=20, t=70, b=40),
        template="plotly_white",
    )
    return fig


def grafico_interpolacao(res: ResultadoInterpolacao) -> go.Figure:
    """Visualiza a reconstrução do dia oculto via Spline Cúbica e Lagrange Local."""
    fig = go.Figure()

    # Pontos conhecidos
    fig.add_trace(
        go.Scatter(
            x=res.dias_restantes,
            y=res.producao_restante,
            mode="markers",
            name="Medições Conhecidas",
            marker=dict(size=9, color="#1E3A8A"),
        )
    )

    # Curva Spline Cúbica
    fig.add_trace(
        go.Scatter(
            x=res.grade_t,
            y=res.grade_spline,
            mode="lines",
            name="Spline Cúbica Natural",
            line=dict(color="#10B981", width=2.5),
        )
    )

    # Curva Lagrange Local (restrita à vizinhança dos nós locais para clareza visual)
    mask_lag = (res.grade_t >= res.nos_lagrange_dias.min()) & (res.grade_t <= res.nos_lagrange_dias.max())
    fig.add_trace(
        go.Scatter(
            x=res.grade_t[mask_lag],
            y=res.grade_lagrange[mask_lag],
            mode="lines",
            name=f"Lagrange Local ({len(res.nos_lagrange_dias)} nós)",
            line=dict(color="#8B5CF6", width=2.2, dash="dash"),
        )
    )

    # Valor real ocultado
    fig.add_trace(
        go.Scatter(
            x=[res.dia_oculto],
            y=[res.valor_real],
            mode="markers",
            name=f"Valor Real (Dia {res.dia_oculto}: {res.valor_real:.1f} m²)",
            marker=dict(size=13, color="#DC2626", symbol="circle-open", line=dict(width=3)),
        )
    )

    # Estimativa Spline
    fig.add_trace(
        go.Scatter(
            x=[res.dia_oculto],
            y=[res.estimativa_spline],
            mode="markers",
            name=f"Estimativa Spline ({res.estimativa_spline:.2f} m²)",
            marker=dict(size=11, color="#10B981", symbol="diamond"),
        )
    )

    # Estimativa Lagrange
    fig.add_trace(
        go.Scatter(
            x=[res.dia_oculto],
            y=[res.estimativa_lagrange_local],
            mode="markers",
            name=f"Estimativa Lagrange ({res.estimativa_lagrange_local:.2f} m²)",
            marker=dict(size=11, color="#8B5CF6", symbol="x"),
        )
    )

    fig.update_layout(
        title=f"Reconstrução do Dia {res.dia_oculto} ('Dia sem Medição') por Interpolação",
        xaxis_title="Dia de Obra",
        yaxis_title="Produção Diária (m²)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=410,
        margin=dict(l=40, r=20, t=70, b=40),
        template="plotly_white",
    )
    return fig
