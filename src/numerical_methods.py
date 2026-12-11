"""Métodos de Cálculo Numérico aplicados ao histórico de RDO."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import integrate, interpolate, stats


@dataclass
class ResultadoIntegracao:
    """Resultados da integração numérica da taxa de produção diária."""

    dias: np.ndarray
    producao_diaria: np.ndarray
    soma_discreta: float
    integral_trapezios: float
    integral_simpson: float
    curva_discreta_acumulada: np.ndarray
    curva_trapezios_acumulada: np.ndarray
    curva_simpson_acumulada: np.ndarray
    diferenca_trap_vs_discreta: float
    diferenca_simp_vs_discreta: float
    erro_rel_trap_pct: float
    erro_rel_simp_pct: float
    observacao_simpson: str


@dataclass
class ResultadoAjusteCurvas:
    """Resultados do ajuste por Mínimos Quadrados (Linear e Polinomial Grau 2)."""

    dias: np.ndarray
    producao_acumulada: np.ndarray
    coef_linear: tuple[float, float]  # (a1, a0) -> a1*t + a0
    coef_quadratico: tuple[float, float, float]  # (b2, b1, b0) -> b2*t^2 + b1*t + b0
    r2_linear: float
    r2_quadratico: float
    rmse_linear: float
    rmse_quadratico: float
    dia_meta_linear: float | None
    dia_meta_quadratico: float | None
    atraso_linear_dias: float | None
    atraso_quadratico_dias: float | None
    probabilidade_atraso_pct: float
    taxa_necessaria_restante: float | None


@dataclass
class ResultadoInterpolacao:
    """Resultados da interpolação numérica para dia ocultado."""

    dia_oculto: int
    valor_real: float
    estimativa_spline: float
    estimativa_lagrange_local: float
    erro_abs_spline: float
    erro_rel_spline_pct: float
    erro_abs_lagrange: float
    erro_rel_lagrange_pct: float
    dias_restantes: np.ndarray
    producao_restante: np.ndarray
    grade_t: np.ndarray
    grade_spline: np.ndarray
    grade_lagrange: np.ndarray
    nos_lagrange_dias: np.ndarray
    eh_extrapolacao: bool


def _regra_trapezios_composta(x: np.ndarray, y: np.ndarray) -> float:
    """Implementação explícita da Regra dos Trapézios Composta."""
    if len(x) < 2:
        return 0.0
    total = 0.0
    for i in range(len(x) - 1):
        h = float(x[i + 1] - x[i])
        total += (h / 2.0) * float(y[i] + y[i + 1])
    return total


def _regra_simpson_composta(x: np.ndarray, y: np.ndarray) -> tuple[float, str]:
    """Implementação da Regra 1/3 de Simpson Composta (com 3/8 se subintervalos ímpares)."""
    n_pontos = len(x)
    n_sub = n_pontos - 1
    if n_sub < 1:
        return 0.0, "Dados insuficientes para integração."
    if n_sub == 1:
        h = float(x[1] - x[0])
        return (h / 2.0) * float(y[0] + y[1]), "Apenas 1 subintervalo: aplicada Regra do Trapézio."

    h = float(x[1] - x[0])
    if n_sub % 2 == 0:
        soma_impares = float(np.sum(y[1:-1:2]))
        soma_pares = float(np.sum(y[2:-1:2]))
        integral = (h / 3.0) * (float(y[0]) + 4.0 * soma_impares + 2.0 * soma_pares + float(y[-1]))
        msg = f"Número par de subintervalos (n = {n_sub}): Regra 1/3 de Simpson Composta exata."
        return integral, msg

    # n_sub é ímpar: usa 1/3 de Simpson até n_sub - 3 e 3/8 de Simpson nos últimos 3 subintervalos
    if n_sub >= 3:
        corte = n_pontos - 3
        integral_13 = 0.0
        if corte > 1:
            y_13 = y[:corte]
            soma_imp = float(np.sum(y_13[1:-1:2]))
            soma_par = float(np.sum(y_13[2:-1:2]))
            integral_13 = (h / 3.0) * (float(y_13[0]) + 4.0 * soma_imp + 2.0 * soma_par + float(y_13[-1]))

        y_38 = y[corte - 1:]
        integral_38 = (3.0 * h / 8.0) * (
            float(y_38[0]) + 3.0 * float(y_38[1]) + 3.0 * float(y_38[2]) + float(y_38[3])
        )
        if n_sub == 3:
            msg = "Número ímpar de subintervalos (n = 3): aplicada Regra 3/8 de Simpson."
        else:
            msg = (
                f"Número ímpar de subintervalos (n = {n_sub}): combinada Regra 1/3 de Simpson "
                f"nos primeiros {n_sub - 3} intervalos com Regra 3/8 de Simpson nos 3 últimos."
            )
        return integral_13 + integral_38, msg

    integral = _regra_trapezios_composta(x, y)
    return integral, "Fallback para Trapézios."


def calcular_integracao_numerica(df: pd.DataFrame) -> ResultadoIntegracao:
    """Integra a taxa de produção diária pelos métodos dos Trapézios e 1/3 de Simpson."""
    dias = df["Dia"].to_numpy(dtype=float)
    producao = df["Produção Diária (m²)"].to_numpy(dtype=float)

    soma_discreta = float(np.sum(producao))
    integral_trap = _regra_trapezios_composta(dias, producao)
    integral_simp, obs_simp = _regra_simpson_composta(dias, producao)

    # Validação cruzada com SciPy
    _ = float(integrate.trapezoid(producao, dias))
    _ = float(integrate.simpson(producao, x=dias)) if len(dias) >= 3 else integral_trap

    curva_discreta = np.cumsum(producao)
    curva_trap = np.zeros_like(producao, dtype=float)
    curva_simp = np.zeros_like(producao, dtype=float)

    for k in range(1, len(dias)):
        curva_trap[k] = _regra_trapezios_composta(dias[: k + 1], producao[: k + 1])
        curva_simp[k], _ = _regra_simpson_composta(dias[: k + 1], producao[: k + 1])

    dif_trap = integral_trap - soma_discreta
    dif_simp = integral_simp - soma_discreta
    erro_trap_pct = abs(dif_trap) / soma_discreta * 100.0 if soma_discreta > 0 else 0.0
    erro_simp_pct = abs(dif_simp) / soma_discreta * 100.0 if soma_discreta > 0 else 0.0

    return ResultadoIntegracao(
        dias=dias,
        producao_diaria=producao,
        soma_discreta=soma_discreta,
        integral_trapezios=integral_trap,
        integral_simpson=integral_simp,
        curva_discreta_acumulada=curva_discreta,
        curva_trapezios_acumulada=curva_trap,
        curva_simpson_acumulada=curva_simp,
        diferenca_trap_vs_discreta=dif_trap,
        diferenca_simp_vs_discreta=dif_simp,
        erro_rel_trap_pct=erro_trap_pct,
        erro_rel_simp_pct=erro_simp_pct,
        observacao_simpson=obs_simp,
    )


def _minimos_quadrados_polinomial(x: np.ndarray, y: np.ndarray, grau: int) -> np.ndarray:
    """Resolve os Mínimos Quadrados via equações normais (A^T A c = A^T y)."""
    # Matriz de Vandermonde em ordem decrescente de potência [x^grau, ..., x, 1]
    matriz_a = np.vander(x, N=grau + 1, increasing=False)
    ata = matriz_a.T @ matriz_a
    aty = matriz_a.T @ y
    coef = np.linalg.solve(ata, aty)
    return coef


def _metricas_ajuste(y_real: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Calcula R² e RMSE."""
    residuos = y_real - y_pred
    ss_res = float(np.sum(residuos ** 2))
    ss_tot = float(np.sum((y_real - np.mean(y_real)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(np.mean(residuos ** 2)))
    return r2, rmse


def _resolver_meta_quadratica(
    coef_quad: tuple[float, float, float],
    meta_m2: float,
    ultimo_dia: float,
) -> float | None:
    """Encontra o dia positivo em que b2*t^2 + b1*t + b0 = meta_m2 na região de avanço."""
    b2, b1, b0 = coef_quad
    if abs(b2) < 1e-9:
        return (meta_m2 - b0) / b1 if abs(b1) > 1e-9 else None

    c = b0 - meta_m2
    discriminante = b1 ** 2 - 4.0 * b2 * c
    if discriminante < 0:
        return None

    raiz_delta = float(np.sqrt(discriminante))
    r1 = (-b1 - raiz_delta) / (2.0 * b2)
    r2 = (-b1 + raiz_delta) / (2.0 * b2)
    raizes_pos = sorted([r for r in (r1, r2) if r > 0])
    if not raizes_pos:
        return None

    # Seleciona raiz onde a derivada (2*b2*t + b1) é positiva (curva crescente)
    raizes_crescentes = [r for r in raizes_pos if (2.0 * b2 * r + b1) > 0]
    if not raizes_crescentes:
        return None

    futuras = [r for r in raizes_crescentes if r >= ultimo_dia - 1.0]
    return futuras[0] if futuras else raizes_crescentes[-1]


def calcular_ajuste_curvas(
    df: pd.DataFrame,
    meta_m2: float = 1000.0,
    prazo_previsto: int = 25,
) -> ResultadoAjusteCurvas:
    """Ajusta curvas Linear e Polinomial Grau 2 sobre a produção acumulada."""
    dias = df["Dia"].to_numpy(dtype=float)
    producao = df["Produção Diária (m²)"].to_numpy(dtype=float)
    acumulado = np.cumsum(producao)

    # Regressão Linear: a1 * t + a0
    c1 = _minimos_quadrados_polinomial(dias, acumulado, grau=1)
    a1, a0 = float(c1[0]), float(c1[1])
    y_lin = a1 * dias + a0
    r2_lin, rmse_lin = _metricas_ajuste(acumulado, y_lin)

    # Regressão Polinomial Grau 2: b2 * t^2 + b1 * t + b0
    if len(dias) >= 3:
        c2 = _minimos_quadrados_polinomial(dias, acumulado, grau=2)
        b2, b1, b0 = float(c2[0]), float(c2[1]), float(c2[2])
    else:
        b2, b1, b0 = 0.0, a1, a0
    y_quad = b2 * (dias ** 2) + b1 * dias + b0
    r2_quad, rmse_quad = _metricas_ajuste(acumulado, y_quad)

    dia_meta_lin = (meta_m2 - a0) / a1 if a1 > 1e-9 else None
    dia_meta_quad = _resolver_meta_quadratica((b2, b1, b0), meta_m2, float(dias[-1]))

    atraso_lin = (dia_meta_lin - prazo_previsto) if dia_meta_lin is not None else None
    atraso_quad = (dia_meta_quad - prazo_previsto) if dia_meta_quad is not None else None

    # Cálculo da probabilidade estatística de atraso em relação ao prazo previsto
    acumulado_atual = float(acumulado[-1])
    dia_atual = float(dias[-1])
    dias_restantes_prazo = prazo_previsto - dia_atual

    if acumulado_atual >= meta_m2:
        prob_atraso = 0.0
        taxa_necessaria = 0.0
    elif dias_restantes_prazo <= 0:
        prob_atraso = 100.0
        taxa_necessaria = None
    else:
        taxa_necessaria = (meta_m2 - acumulado_atual) / dias_restantes_prazo
        media_diaria = float(np.mean(producao))
        desvio_diario = float(np.std(producao, ddof=1)) if len(producao) > 1 else 0.0

        if desvio_diario <= 1e-9:
            prob_atraso = 100.0 if media_diaria < taxa_necessaria else 0.0
        else:
            # Erro padrão da média futura nos dias restantes + incerteza da média amostral
            erro_padrao = desvio_diario * np.sqrt((1.0 / dias_restantes_prazo) + (1.0 / len(producao)))
            t_stat = (taxa_necessaria - media_diaria) / erro_padrao
            prob_atraso = float(stats.t.cdf(t_stat, df=max(1, len(producao) - 1)) * 100.0)

    return ResultadoAjusteCurvas(
        dias=dias,
        producao_acumulada=acumulado,
        coef_linear=(a1, a0),
        coef_quadratico=(b2, b1, b0),
        r2_linear=r2_lin,
        r2_quadratico=r2_quad,
        rmse_linear=rmse_lin,
        rmse_quadratico=rmse_quad,
        dia_meta_linear=dia_meta_lin,
        dia_meta_quadratico=dia_meta_quad,
        atraso_linear_dias=atraso_lin,
        atraso_quadratico_dias=atraso_quad,
        probabilidade_atraso_pct=prob_atraso,
        taxa_necessaria_restante=taxa_necessaria,
    )


def avaliar_polinomio_lagrange(x_nos: np.ndarray, y_nos: np.ndarray, x_eval: np.ndarray | float) -> np.ndarray:
    """Avalia o polinômio interpolador de Lagrange L(x) = sum y_i * l_i(x)."""
    x_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))
    resultado = np.zeros_like(x_arr, dtype=float)
    n = len(x_nos)

    for i in range(n):
        termo_base = np.ones_like(x_arr, dtype=float)
        for j in range(n):
            if i != j:
                termo_base *= (x_arr - x_nos[j]) / (x_nos[i] - x_nos[j])
        resultado += y_nos[i] * termo_base

    return resultado


def calcular_interpolacao_dia_oculto(
    df: pd.DataFrame,
    dia_oculto: int,
    num_vizinhos_lagrange: int = 4,
) -> ResultadoInterpolacao:
    """Oculta um dia da série e estima sua produção com Spline Cúbica e Lagrange Local."""
    dias = df["Dia"].to_numpy(dtype=float)
    producao = df["Produção Diária (m²)"].to_numpy(dtype=float)

    mascara = dias != float(dia_oculto)
    if np.all(mascara):
        raise ValueError(f"Dia {dia_oculto} não encontrado no histórico.")

    valor_real = float(producao[~mascara][0])
    dias_restantes = dias[mascara]
    prod_restante = producao[mascara]

    eh_extrapolacao = dia_oculto <= int(dias[0]) or dia_oculto >= int(dias[-1])

    # 1. Spline Cúbica (SciPy)
    spline = interpolate.CubicSpline(dias_restantes, prod_restante, bc_type="natural", extrapolate=True)
    est_spline = float(spline(float(dia_oculto)))

    # 2. Lagrange Local (seleciona os k nós mais próximos para evitar fenômeno de Runge)
    k = min(max(2, num_vizinhos_lagrange), len(dias_restantes))
    indices_vizinhos = np.argsort(np.abs(dias_restantes - float(dia_oculto)))[:k]
    indices_vizinhos = np.sort(indices_vizinhos)
    nos_x = dias_restantes[indices_vizinhos]
    nos_y = prod_restante[indices_vizinhos]
    est_lagrange = float(avaliar_polinomio_lagrange(nos_x, nos_y, float(dia_oculto))[0])

    grade_t = np.linspace(float(dias_restantes[0]), float(dias_restantes[-1]), 200)
    grade_spline = spline(grade_t)
    grade_lagrange = avaliar_polinomio_lagrange(nos_x, nos_y, grade_t)

    erro_abs_spline = abs(est_spline - valor_real)
    erro_abs_lagrange = abs(est_lagrange - valor_real)
    erro_rel_spline = (erro_abs_spline / valor_real * 100.0) if valor_real > 0 else 0.0
    erro_rel_lagrange = (erro_abs_lagrange / valor_real * 100.0) if valor_real > 0 else 0.0

    return ResultadoInterpolacao(
        dia_oculto=dia_oculto,
        valor_real=valor_real,
        estimativa_spline=est_spline,
        estimativa_lagrange_local=est_lagrange,
        erro_abs_spline=erro_abs_spline,
        erro_rel_spline_pct=erro_rel_spline,
        erro_abs_lagrange=erro_abs_lagrange,
        erro_rel_lagrange_pct=erro_rel_lagrange,
        dias_restantes=dias_restantes,
        producao_restante=prod_restante,
        grade_t=grade_t,
        grade_spline=grade_spline,
        grade_lagrange=grade_lagrange,
        nos_lagrange_dias=nos_x,
        eh_extrapolacao=eh_extrapolacao,
    )
