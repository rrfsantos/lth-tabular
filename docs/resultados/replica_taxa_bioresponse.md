# Réplica da taxa no Bioresponse (25/11/2026)

Análise **posterior ao teste**, só na validação. Protocolo:
[`docs/decisoes/2026-11-25_replicacao_taxa_bioresponse.md`](../decisoes/2026-11-25_replicacao_taxa_bioresponse.md).
Regra no commit local e8c2fc6 (10:39:27); execução a partir das 10:39:46.
Fonte: `results/optuna_taxa/replicacao_Bioresponse.json` (commit 53a6fe7).

| Semente | 3×10⁻⁴ (congelada) | 1,36×10⁻⁴ | Diferença | Em exemplos (de 309) |
|---|---|---|---|---|
| 0 | 0,7638 | 0,7864 | +0,0227 | +7 |
| 1 | 0,7670 | 0,7379 | −0,0291 | −9 |
| 2 | 0,7573 | 0,7573 | 0,0000 | 0 |
| 3 | 0,7573 | 0,7767 | +0,0194 | +6 |
| 4 | 0,7573 | 0,7767 | +0,0194 | +6 |

- **Critério operacional:** ganho médio de +0,0065 > 0,005 → "se repete (reforça a limitação)". Em média, 2 exemplos de
  validação, para um limiar equivalente a 1,5.
- **Evidência estatística:** IC 95% [−0,0129; +0,0207], que **inclui zero**; Wilcoxon p = 0,75 (descritivo).
  Inconclusiva: não sustenta que a taxa alternativa seja superior, nem que seja equivalente ou inferior.
- **Consequência:** a taxa 3×10⁻⁴ permanece congelada; H1 e H4 não são refeitas. O resultado entra como limitação.
- **Alcance:** sementes diferentes das da busca, mas a **mesma partição de validação**. Os +0,011 do Optuna vêm das duas
  sementes usadas na busca.
- **Conferência:** com 3×10⁻⁴, a acurácia de validação coincidiu com a rodada 0 da matriz nas cinco sementes.
- **Energia:** 10,16 Wh (soma de `energia.jsonl`, coerente com `codecarbon.csv`). Nesse arquivo, as duas taxas têm o mesmo
  nome de tarefa: distinga pelo campo `taxa` e não use `duracao`. Em `emissions_base_0cf1719a…csv`, 5 das 10 linhas têm
  energia zero; não o use para totais. A causa das linhas zeradas não foi confirmada.
