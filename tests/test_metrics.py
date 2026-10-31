import numpy as np

from lth.data import somar_atributos_ruido
from lth.metrics import razao_ruido, sobrevivencia_por_atributo


def test_sobrevivencia_e_razao_ruido():
    m = np.ones((4, 6))
    m[:, 4:] = 0
    s = sobrevivencia_por_atributo(m)
    assert list(s) == [1, 1, 1, 1, 0, 0]
    assert razao_ruido(s, [4, 5]) == 0.0


def test_somar_atributos_ruido():
    X = np.zeros((5, 4), dtype=np.float32)
    X2, idx = somar_atributos_ruido(X, 0.5, semente=0)
    assert X2.shape == (5, 6)
    assert list(idx) == [4, 5]
