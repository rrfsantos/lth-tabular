#!/usr/bin/env python3
"""Corrige o caminho do teste para a matriz (12/11/2026): um avaliacao.json por semente.

Até aqui a avaliação final gravava results/<experimento>/teste/avaliacao.json, um arquivo por experimento.
Com uma semente (o piloto) funcionava; com 5 sementes, a semente 1 encontraria o arquivo da semente 0 e
pararia com "outra assinatura; não sobrescrevo o teste". A correção grava
results/<experimento>/teste/s<semente>/avaliacao.json, e a agregação passa a ler esse caminho.

Rode na raiz do repositório:  python corrigir_teste_por_semente.py
Edita só o código-fonte das células dos notebooks 04 (avaliacao.py e test_avaliacao.py) e 06 (aggregate.py),
mais os textos de "Esperado". Depois rode 04, 05 e 06 de novo: eles regravam src/ e tests/ e recalculam o
teste do piloto no caminho novo (nada é treinado). Só a assinatura do tipo "avaliacao" muda.
"""
import json
import sys
from pathlib import Path

RAIZ = Path.cwd()
if not (RAIZ / "src" / "lth").is_dir():
    sys.exit("Rode este script na raiz do repositório lth-tabular.")

TESTE_NOVO = '''

def test_sementes_diferentes_nao_colidem(tmp_path):
    # Matriz: cada semente grava o próprio teste (results/<exp>/teste/s<semente>/avaliacao.json).
    d = dados_sinteticos()
    for s in (0, 1):
        cfg = {**config_pequena(), "semente": s,
               "avaliacao": {"rodadas_fixas": [0, 2], "niveis_ruido": [0.0], "metodos": ["bilhete"], "arvores": False}}
        rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
        congelar(cfg, raiz=tmp_path)
        t = avaliar_final(cfg, raiz=tmp_path, carregar=lambda n: d, **SILENCIO)
        assert set(t["semente"]) == {s}
    assert len(list(tmp_path.glob("results/teste/teste/s*/avaliacao.json"))) == 2'''

TROCAS = {
    "04_linhas_de_base.ipynb": [
        ("# Os resultados ficam em results/<experimento do nível>/teste/avaliacao.json.",
         "# Os resultados ficam em results/<experimento do nível>/teste/s<semente>/avaliacao.json (um por semente;\n"
         "# antes de 12/11 era um arquivo por experimento, o que fazia a semente 1 colidir com a semente 0)."),
        ('arq = Path(raiz) / "results" / cfg["experimento"] / "teste" / "avaliacao.json"',
         'arq = Path(raiz) / "results" / cfg["experimento"] / "teste" / f"s{sementes(cfg)[\'inicializacao\']}" / "avaliacao.json"'),
        ('    assert list(a["acc_teste"]) == list(b["acc_teste"])',
         '    assert list(a["acc_teste"]) == list(b["acc_teste"])' + TESTE_NOVO),
        ("Esperado: `16 passed`.", "Esperado: `17 passed`."),
    ],
    "06_agregacao.ipynb": [
        ("# Lê as avaliações finais (results/<experimento>/teste/avaliacao.json, produzidas por lth.avaliacao depois do",
         "# Lê as avaliações finais (results/<experimento>/teste/s<semente>/avaliacao.json, produzidas por lth.avaliacao depois do"),
        ('glob("results/*/teste/avaliacao.json")', 'glob("results/*/teste/s*/avaliacao.json")'),
        ("`89 passed, 1 deselected`", "`94 passed, 1 deselected`"),
        ("Lê `results/piloto_v4*/teste/avaliacao.json`", "Lê `results/piloto_v4*/teste/s*/avaliacao.json`"),
    ],
}

for nome, trocas in TROCAS.items():
    arq = RAIZ / "notebooks" / nome
    nb = json.loads(arq.read_text(encoding="utf-8"))
    for antigo, novo in trocas:
        achou = 0
        for c in nb["cells"]:
            s = "".join(c["source"])
            if novo in s:
                achou = -1
                break
            if antigo in s:
                c["source"] = s.replace(antigo, novo, 1).splitlines(keepends=True)
                achou += 1
        if achou == 0:
            sys.exit(f"{nome}: não achei o trecho a trocar:\n  {antigo[:90]}\nNada foi gravado neste notebook.")
        print(f"{nome}: {'já estava' if achou == -1 else 'trocado'} · {novo.splitlines()[0][:70]}")
    arq.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("Pronto. Agora rode 04, 05 e 06 de novo e faça o commit.")
