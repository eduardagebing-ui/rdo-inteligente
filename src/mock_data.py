"""Dados iniciais (Mock Data) e constantes do projeto RDO Inteligente."""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd

META_TOTAL_M2 = 1000.0
PRAZO_PREVISTO_DIAS = 25
SERVICO_OBRA = "Execução de Alvenaria Estrutural"

COLUNAS_RDO = [
    "Dia",
    "Data",
    "Clima",
    "Efetivo",
    "Produção Diária (m²)",
    "Consumo de Argamassa (kg)",
    "Observações",
]

OPCOES_CLIMA = ["Sol", "Nublado", "Chuva"]


def _gerar_dias_uteis(data_inicio: date, quantidade: int) -> list[str]:
    """Gera datas em dias úteis (segunda a sexta) no formato DD/MM/AAAA."""
    datas: list[str] = []
    atual = data_inicio
    while len(datas) < quantidade:
        if atual.weekday() < 5:
            datas.append(atual.strftime("%d/%m/%Y"))
        atual += timedelta(days=1)
    return datas


def carregar_dados_iniciais() -> pd.DataFrame:
    """Retorna o histórico inicial de 15 dias úteis de execução de alvenaria estrutural."""
    datas = _gerar_dias_uteis(date(2026, 3, 2), 15)

    registros = [
        (1, datas[0], "Sol", 8, 42.0, 650.0, "Início da marcação da primeira fiada e elevação do bloco A."),
        (2, datas[1], "Sol", 8, 44.5, 690.0, "Bom rendimento na fachada norte; conferência de prumo e nível ok."),
        (3, datas[2], "Nublado", 8, 39.0, 605.0, "Pequena parada de 30 min para recebimento e descarga de paletes."),
        (4, datas[3], "Chuva", 5, 18.5, 290.0, "Chuva moderada pela manhã; equipe realocada para áreas internas."),
        (5, datas[4], "Sol", 9, 46.0, 715.0, "Reforço de 1 pedreiro para compensar atraso do dia chuvoso."),
        (6, datas[5], "Sol", 9, 47.5, 740.0, "Produtividade elevada no pavimento tipo com argamassa estabilizada."),
        (7, datas[6], "Nublado", 8, 40.0, 620.0, "Execução de vergas e contravergas nos vãos de esquadrias."),
        (8, datas[7], "Chuva", 4, 15.0, 235.0, "Chuva intensa à tarde; paralisação parcial da frente externa."),
        (9, datas[8], "Nublado", 7, 36.5, 570.0, "1 pedreiro ausente; execução de grauteamento e limpeza de canaletas."),
        (10, datas[9], "Sol", 8, 43.0, 665.0, "Retomada do ritmo normal de assentamento na ala leste."),
        (11, datas[10], "Sol", 9, 45.5, 705.0, "Atraso de 40 min na betoneira; boa recuperação no turno da tarde."),
        (12, datas[11], "Chuva", 6, 22.0, 345.0, "Garoa contínua; frente mantida apenas em paredes internas cobertas."),
        (13, datas[12], "Sol", 8, 41.5, 645.0, "Conferência de esquadro e alinhamento pela fiscalização da obra."),
        (14, datas[13], "Nublado", 8, 38.5, 600.0, "Atraso pontual no fornecimento de blocos 14x19x39 no fim do dia."),
        (15, datas[14], "Sol", 9, 44.5, 690.0, "Conclusão da alvenaria do 2º pavimento sem intercorrências."),
    ]

    df = pd.DataFrame(registros, columns=COLUNAS_RDO)
    return df


def proximo_dia_util(ultima_data_str: str) -> str:
    """Calcula o próximo dia útil a partir de uma data em DD/MM/AAAA."""
    dia, mes, ano = map(int, ultima_data_str.split("/"))
    atual = date(ano, mes, dia) + timedelta(days=1)
    while atual.weekday() >= 5:
        atual += timedelta(days=1)
    return atual.strftime("%d/%m/%Y")
