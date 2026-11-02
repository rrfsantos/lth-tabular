Os três notebooks montam, em sequência, o experimento central do projeto de IA: os dados, depois a poda, depois os controles que mostram se o bilhete é especial. Cada um grava código no repositório (`src/lth/`) e testes (`tests/`), e por isso o próximo notebook já pode usar o que o anterior construiu.

## 01 · Dados (`01_dados.ipynb`)

**Para que serve:** garantir que todos os métodos (bilhete, controles, árvores, rede densa) recebam exatamente os mesmos dados, preparados do mesmo jeito.

**O que construímos (`lth/data.py`):**
- **Download:** baixa do OpenML os conjuntos do benchmark de Grinsztajn et al., na versão já processada, com alvo binário e classes balanceadas.
- **Divisão do protocolo:** 70% para treino, até 10.000 linhas. Os 30% restantes vão 30% para validação e 70% para teste, cada parte com no máximo 50.000 linhas, sempre com semente fixa.
- **Normalização:** ajustada só no treino e depois aplicada à validação e ao teste.
- **Ruído da H4:** soma colunas falsas, sem relação com o alvo, e guarda as posições delas.

**Resultado:** testes passando e os 5 conjuntos escolhidos conferidos (tamanhos e cerca de 50% em cada classe). No electricity: 10.000 linhas de treino, 3.463 de validação, 8.079 de teste e 7 atributos.

## 02 · Treino e poda (`02_treino_e_poda.ipynb`)

**Para que serve:** encontrar o bilhete premiado com o método de Frankle e Carbin e medir quanto isso custa.

**O que construímos:**
- **`lth/train.py`:** treina a MLP (512, 256, 128) com a máscara aplicada a cada passo, para que os pesos podados continuem em zero. A acurácia reportada é a do ponto de menor perda de validação, o early stopping, e o tempo de cada treino fica registrado.
- **`lth/pruning/imp.py`:** a poda iterativa. Cada rodada volta os pesos para os valores iniciais (θ₀), treina e corta 20% dos pesos de menor magnitude em cada camada oculta (10% na saída). Ela salva tudo e retoma de onde parou se o processo cair.

**Resultado do piloto (electricity, 1 semente, 15 rodadas):**
- **Custo:** 10,2 segundos por treino, ou cerca de 8 horas de GPU para os 2.800 treinos do projeto. Isso fechou o checkpoint de 4/11.
- **Acurácia:** ficou entre 0,80 e 0,81 do começo ao fim, mesmo com só 3,5% dos pesos. Nada caiu, então ainda não dava para ver se o bilhete tem algo especial.

No caminho, corrigimos um erro meu (máscara no CPU e rede na GPU) e o aviso do `torch.load`.

## 03 · Controles (`03_controles.ipynb`)

**Para que serve:** responder à pergunta da H1: o bilhete é especial, ou qualquer rede com o mesmo número de pesos daria o mesmo resultado?

**O que construímos (`lth/pruning/controles.py`):** dois controles para cada rodada.
- **Reinicialização aleatória:** a mesma máscara do bilhete, com pesos iniciais novos. Testa se θ₀ importa.
- **Máscara aleatória:** os mesmos θ₀, com a máscara sorteada mantendo a quantidade de pesos de cada camada. Testa se a estrutura encontrada pela poda importa.

O notebook também estendeu a poda para 25 rodadas, até 0,4% dos pesos, para chegar onde a rede começa a perder desempenho.

**Resultado:**
- **Até 2,8% dos pesos:** os três empatam. A rede tem folga para treinar com qualquer subconjunto de pesos.
- **De 1,8% a 0,9%:** a máscara aleatória desaba até 0,50, que é acaso. **A estrutura passa a importar.**
- **De 0,6% a 0,4%:** a reinicialização também cai (0,63 em 0,4%), e o bilhete mantém 0,79. **θ₀ passa a importar.**
- **Velocidade:** nas podas intermediárias, o bilhete chega ao melhor ponto bem antes dos controles. Em 16,8%, por exemplo, na iteração 1.000 contra 4.100. É o "aprende mais rápido" do artigo original.

## Onde estamos

O padrão de Frankle e Carbin apareceu num conjunto tabular: os bilhetes existem, mas só se distinguem em podas extremas. Ainda é uma semente e um conjunto. Falta:

1. **Conferir o limite de iterações:** muitas rodadas extremas pararam em 6.000. É o teste com 12.000 que você vai rodar agora.
2. **Repetir o experimento em mais dados:** 5 sementes nos 5 conjuntos, com intervalos de confiança. Isso responde à H1 de verdade.
3. **Rodar as linhas de base e o experimento de ruído:** XGBoost, Random Forest e a rede densa de mesmo orçamento, para a H2 e a H3, e o ruído, para a H4. É o próximo notebook, previsto para 9 a 11/11.
