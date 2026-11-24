import json

import pytest

from lth.diagnostico_taxa import LIMITES, na_borda, tentativas_da_grade, veredito


def test_veredito_usa_o_limiar_da_selecao():
    assert veredito(0.810, 0.806)[0] == "confirma"       # ganho 0,004 <= 0,005
    assert veredito(0.811, 0.806)[0] == "confirma"       # ganho 0,005: empate
    assert veredito(0.812, 0.806)[0] == "diverge"        # ganho 0,006
    assert veredito(0.800, 0.806)[1] == pytest.approx(-0.006)


def test_na_borda():
    assert na_borda(LIMITES[0]) and na_borda(LIMITES[1])
    assert not na_borda(3e-4)


def test_tentativas_da_grade(tmp_path):
    escolha = {"taxa": 0.0003, "sementes_selecao": [100, 101],
               "tabela": [{"taxa": 0.0003, "acc_val": 0.80}, {"taxa": 0.001, "acc_val": 0.79}]}
    (tmp_path / "escolha.json").write_text(json.dumps(escolha), encoding="utf-8")
    grade, escolhida = tentativas_da_grade(tmp_path)
    assert grade == [(0.0003, 0.80), (0.001, 0.79)] and escolhida == 0.0003


def test_tentativas_da_grade_recusa_outras_sementes(tmp_path):
    (tmp_path / "escolha.json").write_text(json.dumps({"taxa": 0.001, "sementes_selecao": [0, 1], "tabela": []}),
                                           encoding="utf-8")
    with pytest.raises(ValueError):
        tentativas_da_grade(tmp_path)
