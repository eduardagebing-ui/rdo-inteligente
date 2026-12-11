"""Módulo de extração estruturada de Relatório Diário de Obra (RDO) via Gemini API ou parser local."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
import re
from typing import Any

try:
    from google import genai
    from google.genai import types
    HAS_GOOGLE_GENAI = True
except ImportError:
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    HAS_GOOGLE_GENAI = False

try:
    from pydantic import BaseModel, Field
    HAS_PYDANTIC = True
except ImportError:
    BaseModel = object  # type: ignore[misc, assignment]
    Field = None  # type: ignore[assignment]
    HAS_PYDANTIC = False


if HAS_PYDANTIC:
    class RDOExtracaoSchema(BaseModel):
        clima: str = Field(description="Condição climática: exatamente 'Sol', 'Nublado' ou 'Chuva'.")
        efetivo: int = Field(description="Número inteiro de pedreiros que trabalharam no dia.")
        producao_m2: float = Field(description="Produção diária de alvenaria em metros quadrados (m²).")
        argamassa_kg: float = Field(description="Consumo total de argamassa em quilogramas (kg).")
        observacoes: str = Field(description="Resumo objetivo das ocorrências, atrasos ou notas de campo.")


SYSTEM_PROMPT = """Você é um assistente técnico de Engenharia Civil especializado em Relatórios Diários de Obra (RDO).
Sua tarefa é extrair dados estruturados de um relato informal de campo sobre execução de alvenaria estrutural.

Regras estritas de saída (JSON):
- clima: deve ser EXATAMENTE um destes valores: "Sol", "Nublado" ou "Chuva".
- efetivo: número inteiro de pedreiros (se não informado, estime 8).
- producao_m2: número decimal com a produção do dia em m² (se não informado, use 0.0).
- argamassa_kg: número decimal com o consumo de argamassa em kg (se não informado, estime 15.5 * producao_m2).
- observacoes: frase curta e profissional resumindo ocorrências, atrasos, faltas de material ou observações técnicas. Se não houver intercorrências, escreva "Execução dentro da normalidade.".
"""


@dataclass
class ResultadoExtracaoRDO:
    """Resultado estruturado da extração de um relato de RDO."""

    clima: str
    efetivo: int
    producao_m2: float
    argamassa_kg: float
    observacoes: str
    modo_utilizado: str
    avisos: list[str]

    def to_json_dict(self) -> dict[str, Any]:
        """Retorna o dicionário JSON estruturado com os campos do RDO."""
        return {
            "Clima": self.clima,
            "Efetivo": self.efetivo,
            "Produção Diária (m²)": round(self.producao_m2, 2),
            "Consumo de Argamassa (kg)": round(self.argamassa_kg, 2),
            "Observações": self.observacoes,
        }

    def to_raw_dict(self) -> dict[str, Any]:
        """Retorna todos os campos do resultado."""
        return asdict(self)


_NUMEROS_EXTENSO = {
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "tres": 3,
    "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8,
    "nove": 9, "dez": 10, "onze": 11, "doze": 12, "treze": 13,
    "quatorze": 14, "catorze": 14, "quinze": 15, "dezesseis": 16,
    "dezessete": 17, "dezoito": 18, "dezenove": 19, "vinte": 20,
}


def _normalizar_clima(valor: str) -> str:
    texto = (valor or "").strip().lower()
    if any(p in texto for p in ("chuva", "chov", "garoa", "temporal", "tempestade")):
        return "Chuva"
    if any(p in texto for p in ("nublado", "nuven", "encoberto", "fechado", "instável", "instavel")):
        return "Nublado"
    return "Sol"


def _parse_float_br(valor: str) -> float:
    limpo = valor.strip().replace(" ", "")
    if "," in limpo and "." in limpo:
        limpo = limpo.replace(".", "").replace(",", ".")
    elif "," in limpo:
        limpo = limpo.replace(",", ".")
    return float(limpo)


def extrair_rdo_fallback(relato: str) -> ResultadoExtracaoRDO:
    """Parser determinístico baseado em regex e regras para o Modo Demonstração."""
    texto = relato.strip()
    texto_lower = texto.lower()
    avisos: list[str] = []

    # 1. Clima
    if re.search(r"\b(sem\s+chuva|não\s+choveu|nao\s+choveu|sol|ensolarado|tempo\s+bom|tempo\s+aberto|céu\s+limpo|ceu\s+limpo)\b", texto_lower):
        clima = "Sol"
    elif re.search(r"\b(chuva|choveu|chuvoso|chovendo|garoa|garoando|temporal|tempestade|aguaceiro)\b", texto_lower):
        clima = "Chuva"
    elif re.search(r"\b(nublado|encoberto|tempo\s+fechado|muitas\s+nuvens|nuvens|parcialmente\s+nublado|instável|instavel)\b", texto_lower):
        clima = "Nublado"
    else:
        clima = "Sol"
        avisos.append("Clima não identificado explicitamente; assumido 'Sol'.")

    # 2. Efetivo (pedreiros)
    efetivo: int | None = None
    padrao_efetivo_num = re.search(
        r"(\d+)\s*(?:pedreiros?|oficiais?|profissionais?|oper[aá]rios?|trabalhadores?|colaboradores?|funcion[aá]rios?|homens)",
        texto_lower,
    )
    if padrao_efetivo_num:
        efetivo = int(padrao_efetivo_num.group(1))
    else:
        padrao_efetivo_label = re.search(r"efetivo\s*(?:de|:|=)?\s*(\d+)", texto_lower)
        if padrao_efetivo_label:
            efetivo = int(padrao_efetivo_label.group(1))
        else:
            padrao_extenso = re.search(
                r"\b(" + "|".join(_NUMEROS_EXTENSO.keys()) + r")\s+(?:pedreiros?|oficiais?|profissionais?|oper[aá]rios?)",
                texto_lower,
            )
            if padrao_extenso:
                efetivo = _NUMEROS_EXTENSO[padrao_extenso.group(1)]

    if efetivo is None:
        efetivo = 8
        avisos.append("Efetivo não informado; assumido padrão de 8 pedreiros.")

    # 3. Produção diária (m²)
    producao_m2: float | None = None
    padrao_prod = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(?:m²|m2|metros?\s*quadrados?)",
        texto_lower,
    )
    if padrao_prod:
        producao_m2 = _parse_float_br(padrao_prod.group(1))
    else:
        padrao_prod_label = re.search(
            r"(?:produ[çc][aã]o|levantamos|executamos|assentamos|fizemos|rendimento)\s*(?:de|:|=)?\s*(\d+(?:[.,]\d+)?)",
            texto_lower,
        )
        if padrao_prod_label:
            producao_m2 = _parse_float_br(padrao_prod_label.group(1))

    if producao_m2 is None:
        producao_m2 = 0.0
        avisos.append("Produção (m²) não identificada; registrado 0.0 m².")

    # 4. Consumo de argamassa (kg)
    argamassa_kg: float | None = None
    padrao_arg_kg = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(?:kg|quilos?|quilogramas?)(?:\s+de\s+argamassa)?",
        texto_lower,
    )
    if padrao_arg_kg:
        argamassa_kg = _parse_float_br(padrao_arg_kg.group(1))
    else:
        padrao_arg_ton = re.search(
            r"(\d+(?:[.,]\d+)?)\s*(?:t|ton|toneladas?)\s*(?:de\s+argamassa)?",
            texto_lower,
        )
        if padrao_arg_ton:
            argamassa_kg = _parse_float_br(padrao_arg_ton.group(1)) * 1000.0
        else:
            padrao_arg_label = re.search(r"argamassa\s*(?:de|:|=)?\s*(\d+(?:[.,]\d+)?)", texto_lower)
            if padrao_arg_label:
                argamassa_kg = _parse_float_br(padrao_arg_label.group(1))

    if argamassa_kg is None:
        argamassa_kg = round(producao_m2 * 15.5, 1) if producao_m2 > 0 else 0.0
        avisos.append(
            f"Consumo de argamassa não informado; estimado com índice técnico de 15,5 kg/m² ({argamassa_kg:.1f} kg)."
        )

    # 5. Observações
    observacoes = _extrair_observacoes_fallback(texto)

    return ResultadoExtracaoRDO(
        clima=clima,
        efetivo=max(0, efetivo),
        producao_m2=max(0.0, producao_m2),
        argamassa_kg=max(0.0, argamassa_kg),
        observacoes=observacoes,
        modo_utilizado="Modo Demonstração (Parser Local)",
        avisos=avisos,
    )


def _extrair_observacoes_fallback(texto: str) -> str:
    """Seleciona sentenças relevantes de ocorrências/observações do relato."""
    sentencas = [s.strip() for s in re.split(r"[.;\n]+", texto) if s.strip()]
    palavras_ocorrencia = (
        "atraso", "atrasou", "falta", "faltou", "parada", "paralis",
        "problema", "betoneira", "entrega", "bloco", "chuva", "garoa",
        "realoc", "conferência", "conferencia", "fiscaliza", "obs",
        "intercorr", "acidente", "manutenção", "manutencao", "ausente",
        "hora", "min", "pavimento", "bloco", "ala", "fachada",
    )

    relevantes: list[str] = []
    for sentenca in sentencas:
        s_low = sentenca.lower()
        tem_ocorrencia = any(p in s_low for p in palavras_ocorrencia)
        so_metrica = bool(
            re.search(r"(\d+\s*pedreiro|\d+(?:[.,]\d+)?\s*(?:m²|m2|metros?\s*quadrados?|kg|quilos?))", s_low)
        )
        if tem_ocorrencia and not so_metrica:
            relevantes.append(sentenca)
        elif tem_ocorrencia and so_metrica:
            # Tenta isolar trecho após vírgula/conjunção se houver ocorrência clara
            partes = re.split(r",\s*|\s+mas\s+|\s+porém\s+|\s+porem\s+", sentenca, flags=re.IGNORECASE)
            extras = [
                p.strip() for p in partes
                if any(k in p.lower() for k in ("atraso", "falta", "parada", "paralis", "entrega", "problema", "ausente", "chuva", "garoa"))
            ]
            if extras:
                relevantes.extend(extras)

    if relevantes:
        texto_obs = "; ".join(dict.fromkeys(relevantes))
        return texto_obs[0].upper() + texto_obs[1:] + ("." if not texto_obs.endswith(".") else "")

    return "Execução registrada sem intercorrências adicionais."


def extrair_rdo_com_gemini(relato: str, api_key: str | None = None) -> ResultadoExtracaoRDO:
    """Extrai dados estruturados do relato usando Google Gemini (google-genai)."""
    chave = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not chave:
        raise ValueError("Variável de ambiente GEMINI_API_KEY não configurada.")
    if not HAS_GOOGLE_GENAI:
        raise ImportError("Pacote 'google-genai' não está instalado no ambiente.")

    client = genai.Client(api_key=chave)
    prompt = f"Extraia os campos do seguinte relato de RDO:\n\n\"\"\"\n{relato.strip()}\n\"\"\""

    config_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "temperature": 0.1,
    }
    if HAS_PYDANTIC:
        config_kwargs["response_schema"] = RDOExtracaoSchema

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    raw_text = (response.text or "").strip()
    dados = json.loads(raw_text)

    clima = _normalizar_clima(str(dados.get("clima", "Sol")))
    efetivo = max(0, int(dados.get("efetivo", 8)))
    producao_m2 = max(0.0, float(dados.get("producao_m2", 0.0)))
    argamassa_kg = max(0.0, float(dados.get("argamassa_kg", 0.0)))
    observacoes = str(dados.get("observacoes", "Execução dentro da normalidade.")).strip()

    return ResultadoExtracaoRDO(
        clima=clima,
        efetivo=efetivo,
        producao_m2=producao_m2,
        argamassa_kg=argamassa_kg,
        observacoes=observacoes or "Execução dentro da normalidade.",
        modo_utilizado="Google Gemini API (gemini-2.5-flash)",
        avisos=[],
    )


def processar_relato_rdo(
    relato: str,
    usar_modo_demo: bool = False,
    api_key: str | None = None,
) -> ResultadoExtracaoRDO:
    """Orquestra a extração via Gemini API com fallback automático se solicitado ou sem chave."""
    if not relato or not relato.strip():
        raise ValueError("O relato do RDO não pode estar vazio.")

    chave = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()

    if usar_modo_demo or not chave or not HAS_GOOGLE_GENAI:
        resultado = extrair_rdo_fallback(relato)
        if not usar_modo_demo and not chave:
            resultado.avisos.insert(0, "GEMINI_API_KEY não detectada; executado com parser local (Modo Demonstração).")
        elif not usar_modo_demo and not HAS_GOOGLE_GENAI:
            resultado.avisos.insert(0, "Biblioteca 'google-genai' ausente; executado com parser local.")
        return resultado

    try:
        return extrair_rdo_com_gemini(relato, api_key=chave)
    except Exception as exc:
        resultado = extrair_rdo_fallback(relato)
        resultado.avisos.insert(0, f"Falha na chamada à Gemini API ({exc}); fallback local aplicado.")
        return resultado
