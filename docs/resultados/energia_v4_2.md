# Medição de energia — matriz v4.2 (22/11/2026)

Rodada completa em 22/11 11:25 · commit 44dda39 · ruído sorteado com a semente · RTX 4060 Laptop · CodeCarbon 3.3.2 offline (BRA, 5 s). Tabelas em `results/energia/`.

## Totais
- 3.255 treinos (3.105 redes + 150 buscas de árvores) · **3,09 kWh · 0,304 kg CO2eq** · ~79 h de máquina (o resumo mostra 80,6 h porque a duração da seleção da taxa sai acumulada no CSV; ~250 s contra ~85 s reais).
- As janelas descartadas de 19/11 (dois processos simultâneos e blocos com ruído fixo, movidos para `results/_descartados/`) não entram: o resumo lê só os resultados vigentes.
- Reprodução: 1.435 treinos comparados com a matriz original, 100% idênticos (diferença máxima 0).

## Por modelo
| Modelo | n | Wh/treino | Wh total | s/treino |
|---|---|---|---|---|
| Bilhete (IMP, rodadas 1–25) | 1.875 | 0,991 | 1.858,9 | 89,8 |
| Máscara aleatória | 375 | 0,993 | 372,3 | 90,5 |
| Reinicialização | 375 | 0,985 | 369,3 | 88,7 |
| MLP densa (rodada 0) | 75 | 0,979 | 73,4 | 87,4 |
| Densa estreita | 375 | 0,771 | 289,0 | 84,7 |
| Seleção da taxa | 30 | 0,938 | 28,1 | (~85) |
| Random Forest (20 tentativas) | 75 | 1,095 | 82,1 | 84,3 |
| XGBoost (20 tentativas) | 75 | 0,267 | 20,0 | 32,5 |

## Leitura (custo)
- O custo por treino do IMP é constante de 100% a 0,4% dos pesos (0,975–1,010 Wh): a máscara zera pesos, mas a multiplicação continua densa. Podar não economiza energia no treino.
- Achar o bilhete custa um ciclo inteiro: ~15,9 Wh até a rodada 15 e ~25,8 Wh nas 26 rodadas, contra 0,98 Wh de uma rede densa (16× e 26×).
- A densa estreita gasta 22% menos (0,77 Wh), caindo de 0,85 (r5) para 0,74 Wh (r25); o ganho é limitado porque a GPU fica subutilizada (overhead fixo).
- XGBoost, com a busca de 20 tentativas, gasta 0,27 Wh: ~3,7× menos que um único treino de MLP.
- O ruído só aumenta a energia no Bioresponse (0,96 → 1,04 → 1,16 Wh; 419 → 838 atributos); nos demais fica estável.

## Composição da potência (limitação)
Potência média ~39,7 W por treino: GPU 15,9 W medida por NVML (~40%); CPU ~3,2 W e RAM ~20 W estimadas pelo CodeCarbon (~60%). Os números absolutos dependem dessas estimativas; as comparações entre métodos são robustas porque todos sofrem o mesmo viés.
