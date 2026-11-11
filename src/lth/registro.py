# Rastreabilidade dos resultados: assinatura de configuração e de código, hash das máscaras e bloqueio da
# retomada.
#
# Cada pasta de resultados (results/<exp>/<método>/s<semente>/) e de máscaras (checkpoints/...) guarda um
# configuracao.json com a assinatura da configuração que a produziu. Cada JSON de resultado guarda o hash
# da assinatura e o commit do código. Ao retomar, o código confere os dois: se a configuração mudou, ou se
# a pasta tem resultados sem assinatura (anteriores a este módulo), para com ConfiguracaoDiferente em vez
# de reaproveitar em silêncio o que foi produzido de outro jeito.
#
# O número de rodadas fica FORA da assinatura: estender a poda de 15 para 25 rodadas reaproveita as rodadas
# 0 a 14, porque elas são idênticas. A rodada 15 é treinada de novo: a última rodada de uma execução não
# poda, então não existe a máscara 16, e para obtê-la é preciso os pesos finais da rodada 15 (o treino é
# determinístico na mesma máquina, então o resultado dela se repete). Tudo o que muda o resultado de uma
# rodada fica DENTRO.
#
# Versão 2 (auditoria de 3/11):
#   - código: a assinatura inclui o hash do código-fonte dos módulos que fazem os cálculos de cada tipo de
#     resultado (MODULOS). Mudar treinar() ou podar_por_magnitude() muda a assinatura e bloqueia a retomada;
#     mudar um README, um notebook ou a análise (ruido.py) não muda. O commit continua como metadado.
#   - máscaras: cada mascara_rr.pt tem o SHA-256 registrado em hashes.json na própria pasta; as máscaras
#     só são lidas por carregar_mascara_conferida(), que confere o hash antes de usar.
# Versão 3 (auditoria da v3): os pesos do melhor ponto da validação (pesos_es_rr.pt) também têm SHA-256 em
# hashes.json; o manifesto registra a fração da classe 1 em cada partição e o ambiente (versões e GPU).

import copy
import datetime
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np

# sementes() e carregar_dados() ficam em lth.data (notebook 01); reexportadas aqui por conveniência.
from lth.data import carregar_dados, sementes  # noqa: F401

ARQUIVO = "configuracao.json"
VERSAO = 3
INDICE_MASCARAS = "hashes.json"   # SHA-256 das máscaras e dos pesos do early stopping de cada pasta

# Módulos cujo código entra na assinatura de cada tipo de resultado.
# metrics.py entra em todos (parecer de 3/11): acurácia, esparsidade e estatísticas também mudam resultados.
_MLP = ("lth.data", "lth.metrics", "lth.models", "lth.masks", "lth.train", "lth.pruning.imp")
MODULOS = {
    "mlp": _MLP,                                         # poda iterativa (e origem das máscaras)
    "controle": _MLP + ("lth.pruning.controles",),       # reinicialização e máscara aleatória
    "densa_estreita": ("lth.data", "lth.metrics", "lth.models", "lth.masks", "lth.train", "lth.baselines"),
    "arvores": ("lth.data", "lth.metrics", "lth.baselines"),
    "selecao_taxa": ("lth.data", "lth.metrics", "lth.models", "lth.masks", "lth.train", "lth.selecao"),
    "avaliacao": ("lth.data", "lth.metrics", "lth.models", "lth.masks", "lth.train", "lth.baselines",
                  "lth.avaliacao"),
}


class ConfiguracaoDiferente(RuntimeError):
    """A pasta tem resultados produzidos com outra configuração (ou sem assinatura)."""


class MascaraAlterada(ConfiguracaoDiferente):
    """O arquivo da máscara não é o que a poda gravou (hash diferente ou não registrado)."""


# ------------------------------------------------------------------ código
def _fonte(modulo):
    # Código-fonte de um módulo, com finais de linha normalizados (o mesmo no Windows e no Colab).
    spec = importlib.util.find_spec(modulo)
    if spec is None or spec.origin is None:
        raise ImportError(f"módulo {modulo} não encontrado para a assinatura de código")
    return Path(spec.origin).read_text(encoding="utf-8").replace("\r\n", "\n")


def versao_codigo(tipo):
    # {módulo: hash de 12 caracteres do código-fonte} dos módulos que calculam o tipo de resultado.
    return {m: hashlib.sha256(_fonte(m).encode()).hexdigest()[:12] for m in MODULOS[tipo]}


# ------------------------------------------------------------------ dados
def impressao_particoes(dados):
    # Hash curto de cada partição (X e y de treino, validação e teste), gravado no manifesto: mostra QUAL
    # partição mudou quando a assinatura muda.
    saida = {}
    for parte in ("treino", "val", "teste"):
        if f"X_{parte}" not in dados:   # dados sem a partição (por exemplo, sem o teste): nada a registrar
            continue
        h = hashlib.sha256()
        for chave in (f"X_{parte}", f"y_{parte}"):
            a = np.ascontiguousarray(dados[chave])
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        saida[parte] = h.hexdigest()[:12]
    return saida


def proporcao_classes(dados):
    # Fração da classe 1 em cada partição (a divisão não é estratificada; a auditoria pede o registro).
    return {parte: round(float(np.mean(dados[f"y_{parte}"])), 4)
            for parte in ("treino", "val", "teste") if f"y_{parte}" in dados}


def ambiente():
    # Versões e hardware, gravados no manifesto (fora da assinatura: a mesma configuração pode rodar no
    # computador e no Colab). A igualdade numérica exata entre ambientes diferentes não é garantida.
    import platform
    info = {"python": platform.python_version(), "numpy": np.__version__}
    for nome in ("torch", "sklearn", "xgboost", "pandas"):
        try:
            info[nome] = __import__(nome).__version__
        except Exception:
            info[nome] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["cudnn_deterministico"] = bool(torch.backends.cudnn.deterministic)
    except Exception:
        pass
    return info


def impressao_dados(dados):
    # Hash curto das três partições juntas: garante que os dados passados ao código são os mesmos da
    # assinatura (mesma divisão, mesmo ruído, mesma normalização).
    return hashlib.sha256(json.dumps(impressao_particoes(dados), sort_keys=True).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ assinatura
def _campos(config, tipo, dados=None, extra=None):
    treino = config.get("treino", {})
    poda = config.get("poda", {})
    base = {
        "versao": VERSAO,
        "tipo": tipo,
        "codigo": versao_codigo(tipo),
        "conjunto": config["conjunto"],
        "atributos_ruido": float(config.get("atributos_ruido", 0.0)),
        "sementes": sementes(config),
        "dados": {"max_treino": config.get("dados", {}).get("max_treino", 10_000),
                  "normalizacao": config.get("dados", {}).get("normalizacao", "quantil")},
    }
    if dados is not None:
        base["impressao_dados"] = impressao_dados(dados)
        base["particoes"] = impressao_particoes(dados)
        base["classe_1_por_particao"] = proporcao_classes(dados)
    if tipo in ("mlp", "controle", "densa_estreita", "selecao_taxa"):
        base["modelo"] = {"ocultas": list(config["modelo"]["ocultas"])}
        base["treino"] = {k: treino.get(k) for k in ("taxa", "batch", "max_iteracoes", "avaliar_a_cada", "paciencia")}
        base["poda"] = {k: poda.get(k) for k in ("taxa_oculta", "taxa_saida")}  # rodadas fica fora, de propósito
    if tipo == "selecao_taxa":
        # A taxa é o que se escolhe: fica fora (a grade e as sementes da seleção entram em extra); a poda não
        # participa da seleção.
        base["treino"].pop("taxa")
        base.pop("poda")
    if tipo == "densa_estreita":
        d = config.get("densa_estreita", {})
        base["densa_estreita"] = {"paciencia": d.get("paciencia", treino.get("paciencia")),
                                  "max_iteracoes": d.get("max_iteracoes")}
    if extra:
        base["extra"] = extra
    return base


def assinatura(config, tipo="mlp", dados=None, extra=None):
    # tipo: "mlp" (poda iterativa), "controle", "densa_estreita", "arvores" ou "selecao_taxa".
    # Devolve {"hash": 12 caracteres, "campos": dicionário normalizado}.
    if tipo not in MODULOS:
        raise ValueError(f"tipo de assinatura desconhecido: {tipo}")
    campos = _campos(config, tipo, dados, extra)
    texto = json.dumps(campos, sort_keys=True, ensure_ascii=False, default=str)
    return {"hash": hashlib.sha256(texto.encode()).hexdigest()[:12], "campos": campos}


def commit_atual(raiz="."):
    # Commit curto do repositório; "+modificado" se há alterações não commitadas em src/. None fora do git.
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=raiz, capture_output=True, text=True,
                           check=True).stdout.strip()
        sujo = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=raiz, capture_output=True,
                              text=True, check=True).stdout.strip()
        return c + ("+modificado" if sujo else "")
    except Exception:
        return None


def _achatar(d, prefixo=""):
    saida = {}
    for k, v in d.items():
        chave = f"{prefixo}{k}"
        if isinstance(v, dict):
            saida.update(_achatar(v, chave + "."))
        else:
            saida[chave] = v
    return saida


def diferencas(campos_a, campos_b):
    # Lista legível dos campos que mudaram: ["treino.max_iteracoes: 6000 -> 12000", ...].
    a, b = _achatar(campos_a), _achatar(campos_b)
    return [f"{k}: {a.get(k)!r} -> {b.get(k)!r}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


# ------------------------------------------------------------------ manifesto da pasta
_PADROES_RESULTADO = ("rodada_*.json", "resultado.json", "mascara_*.pt")


def conferir_pasta(pasta, assin, raiz=".", descricao=None):
    # Garante que a pasta só tem resultados desta configuração. Cria o manifesto se a pasta é nova.
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / ARQUIVO
    if arq.exists():
        salvo = json.loads(arq.read_text(encoding="utf-8"))
        if salvo["hash"] != assin["hash"]:
            mudou = diferencas(salvo["campos"], assin["campos"])
            raise ConfiguracaoDiferente(
                f"{pasta} tem resultados de outra configuração (assinatura {salvo['hash']}, agora {assin['hash']}).\n"
                "Mudou:\n  " + "\n  ".join(mudou) + "\n"
                "Use outro nome de experimento, ou mova/apague a pasta se quiser refazer do zero.")
        return salvo
    antigos = [p.name for padrao in _PADROES_RESULTADO for p in pasta.glob(padrao)]
    if antigos:
        raise ConfiguracaoDiferente(
            f"{pasta} tem {len(antigos)} resultado(s) sem assinatura (anteriores ao registro), por exemplo "
            f"{sorted(antigos)[:3]}. Não dá para saber com que configuração foram feitos. "
            "Use outro nome de experimento, ou mova a pasta para fora de results/ e checkpoints/.")
    manifesto = {"hash": assin["hash"], "campos": assin["campos"], "commit": commit_atual(raiz),
                 "ambiente": ambiente(),
                 "criado_em": datetime.datetime.now().isoformat(timespec="seconds"),
                 "descricao": descricao}
    arq.write_text(json.dumps(manifesto, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return manifesto


def ler_manifesto(pasta):
    arq = Path(pasta) / ARQUIVO
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else None


def exigir_mesma_origem(pasta_origem, assin, o_que="as máscaras"):
    # Para controles e densa estreita: a poda iterativa de onde vêm as máscaras/orçamentos precisa ter sido
    # feita com a mesma configuração de MLP.
    salvo = ler_manifesto(pasta_origem)
    if salvo is None:
        raise ConfiguracaoDiferente(
            f"{pasta_origem} não tem {ARQUIVO}: {o_que} vêm de uma poda sem assinatura. Rode a poda iterativa de novo.")
    if salvo["hash"] != assin["hash"]:
        mudou = diferencas(salvo["campos"], assin["campos"])
        raise ConfiguracaoDiferente(
            f"{o_que.capitalize()} em {pasta_origem} vêm de outra configuração.\nMudou:\n  " + "\n  ".join(mudou))


def carimbar(resumo, assin, raiz="."):
    # Acrescenta assinatura e commit a um resumo de resultado (antes de gravar o JSON).
    resumo["assinatura"] = assin["hash"]
    resumo["commit"] = commit_atual(raiz)
    return resumo


def conferir_resultado(resumo, assin, arq):
    # Ao retomar um JSON já salvo: a assinatura dele precisa ser a atual.
    if resumo.get("assinatura") != assin["hash"]:
        raise ConfiguracaoDiferente(
            f"{arq} foi produzido com assinatura {resumo.get('assinatura')!r}, diferente da atual "
            f"{assin['hash']!r}. Não reaproveito resultados de outra configuração.")
    return resumo


def config_efetiva(config):
    # Cópia da configuração com as sementes explícitas, para gravar junto dos resultados.
    c = copy.deepcopy(config)
    c["sementes"] = sementes(config)
    return c


# ------------------------------------------------------------------ integridade das máscaras
def hash_arquivo(caminho):
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def _indice(pasta):
    arq = Path(pasta) / INDICE_MASCARAS
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}


def registrar_arquivo(caminho):
    # Depois de salvar uma máscara ou os pesos do early stopping: grava o SHA-256 em hashes.json, na mesma pasta.
    caminho = Path(caminho)
    indice = _indice(caminho.parent)
    indice[caminho.name] = hash_arquivo(caminho)
    (caminho.parent / INDICE_MASCARAS).write_text(json.dumps(indice, indent=1, sort_keys=True), encoding="utf-8")
    return indice[caminho.name]


def conferir_arquivo(caminho):
    # Antes de usar uma máscara ou pesos: o SHA-256 do arquivo precisa ser o registrado. Devolve o hash.
    caminho = Path(caminho)
    registrado = _indice(caminho.parent).get(caminho.name)
    if registrado is None:
        raise MascaraAlterada(f"{caminho} não tem hash registrado em {INDICE_MASCARAS}: não sei se é a máscara "
                              "que a poda gravou. Rode a poda iterativa de novo.")
    atual = hash_arquivo(caminho)
    if atual != registrado:
        raise MascaraAlterada(f"{caminho} mudou depois de gravada (SHA-256 {atual[:12]}, registrado "
                              f"{registrado[:12]}). Rode a poda iterativa de novo.")
    return atual


def carregar_mascara_conferida(caminho, dispositivo="cpu"):
    # A única forma de ler máscaras nos controles e nas análises: confere o hash e carrega.
    from lth.masks import carregar_mascara
    conferir_mascara(caminho)
    return carregar_mascara(caminho, dispositivo)


# Nomes usados pelos módulos de poda e controles.
registrar_mascara = registrar_arquivo
conferir_mascara = conferir_arquivo
