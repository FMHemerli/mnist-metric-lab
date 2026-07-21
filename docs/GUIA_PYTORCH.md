# Diário de estudo — aprendendo PyTorch a partir do Keras

> **Status: em estudo.** Este é o meu caderno de aprendizado enquanto migro de
> `model.fit()` (Keras) para o loop de treino escrito à mão (PyTorch), usando os
> dois exercícios bônus do meu minicurso como campo de provas — numa GPU AMD.
> Não é documentação impessoal: é um registro de "aprender em voz alta", com o que
> clicou, o que me confundiu e o que ainda não sei.

Este guia usa o código deste projeto para aprender **PyTorch partindo do Keras**.
A ideia é aprender por contraste: os mesmos dois exercícios estão escritos duas
vezes, e comparar as duas versões é a forma mais rápida de "pegar" o jeito PyTorch
de pensar.

### Checklist de aprendizado

- [x] Tensores e devices — numpy que deriva e vai pra GPU; o `.to(device)` explícito
- [x] Modelo como classe — `nn.Module` com `__init__` + `forward`
- [x] O loop de treino de 4 passos — o que o `fit()` fazia por baixo
- [x] Modos `train`/`eval` e `no_grad` — a disciplina que o Keras escondia
- [x] Loss customizada (triplet) — onde escrever o próprio loop vira vantagem
- [x] PyTorch em AMD/ROCm — instalar a build certa e domar o setup
- [ ] Autograd a fundo — `requires_grad` e o grafo dinâmico (próximo passo)
- [ ] Mixed precision no ROCm — testar `torch.autocast`
- [ ] Mineração de triplets semi-hard — o passo rumo à FaceNet

Sumário:

1. [O que o projeto faz (visão geral)](#1-o-que-o-projeto-faz-visão-geral)
2. [Mapa de tradução: Keras → PyTorch](#2-mapa-de-tradução-keras--pytorch)
3. [Tensores e devices: o "numpy com GPU"](#3-tensores-e-devices-o-numpy-com-gpu)
4. [Anatomia de um modelo: `nn.Module`](#4-anatomia-de-um-modelo-nnmodule)
5. [O loop de treino explícito (o coração do PyTorch)](#5-o-loop-de-treino-explícito-o-coração-do-pytorch)
6. [Exercício 6 — o classificador, lado a lado](#6-exercício-6--o-classificador-lado-a-lado)
7. [Exercício 7 — triplet loss, onde PyTorch brilha](#7-exercício-7--triplet-loss-onde-pytorch-brilha)
8. [A parte que NÃO muda: avaliação em numpy](#8-a-parte-que-não-muda-avaliação-em-numpy)
9. [AMD + ROCm: o que aprendemos no setup](#9-amd--rocm-o-que-aprendemos-no-setup)
10. [Como rodar e experimentar](#10-como-rodar-e-experimentar)
11. [Roteiro de estudo](#11-roteiro-de-estudo)

---

## 1. O que o projeto faz (visão geral)

Dois exercícios do minicurso, transformados em um pacote reutilizável:

- **Exercício 6 — classificação (CNN).** Uma rede convolucional que lê um dígito
  manuscrito (imagem 28×28 do MNIST) e diz qual número é.
- **Exercício 7 — aprendizado de métrica (triplet loss).** Uma rede que aprende
  um *embedding* (um vetor de 64 números por imagem) tal que imagens do mesmo
  dígito fiquem próximas no espaço — treinada só com trios
  (âncora, positivo, negativo), **sem nunca ver um rótulo direto**. É a ideia por
  trás de reconhecimento facial e busca por similaridade.

Cada exercício foi implementado **duas vezes** — TensorFlow/Keras e PyTorch — sobre
os **mesmos dados numpy**. A estrutura:

```
src/mnist_metric_lab/
  data.py           # carrega o MNIST (numpy puro) e gera os triplets
  config.py         # hiperparâmetros, idênticos nos dois backends
  devices.py        # detecta o acelerador ativo (CUDA / ROCm / CPU)
  results.py        # containers de resultado (só numpy)
  evaluation.py     # matriz de confusão, kNN, t-SNE, busca por similaridade
  tf_backend/       # versão TensorFlow/Keras
  torch_backend/    # versão PyTorch  <- foco deste guia
```

O que separa "código PyTorch" de "código genérico" é importante: **só os arquivos
em `torch_backend/` são PyTorch.** Todo o resto (carregar dados, gerar triplets,
avaliar embeddings) é numpy/scikit-learn e serve os dois frameworks igual. Isso já
é uma lição: no mundo real, a maior parte do seu código *não* é o framework de
deep learning — é preparação de dados e avaliação.

---

## 2. Mapa de tradução: Keras → PyTorch

A tabela abaixo é o seu "dicionário". Guarde-a por perto.

| Conceito | Keras (o que você já faz) | PyTorch (o que vai aprender) |
|---|---|---|
| Definir a rede | `keras.Sequential([...])` | subclasse de `nn.Module` com `__init__` + `forward` |
| Camada convolucional | `layers.Conv2D(32, 3, activation="relu")` | `nn.Conv2d(1, 32, 3)` + `nn.ReLU()` (ativação separada) |
| Formato da imagem | NHWC: `(N, 28, 28, 1)` | NCHW: `(N, 1, 28, 28)` |
| Compilar | `model.compile(optimizer, loss, metrics)` | não existe; você cria otimizador e loss como objetos |
| Treinar | `model.fit(x, y, epochs=...)` | você escreve o **loop de treino** à mão |
| Otimizador | string `"adam"` | objeto `torch.optim.Adam(model.parameters())` |
| Loss | string `"sparse_categorical_crossentropy"` | objeto `nn.CrossEntropyLoss()` |
| Prever | `model.predict(x)` | `model.eval()` + `with torch.no_grad(): model(x)` |
| Rodar na GPU | automático | explícito: `model.to(device)`, `x.to(device)` |
| Array numérico | numpy array | `torch.Tensor` (numpy que sabe derivar e ir pra GPU) |

A diferença cultural em uma frase: **Keras esconde o loop de treino; PyTorch te dá
o loop de treino.** Parece mais trabalho — e é — mas é também de onde vem a
flexibilidade. O exercício 7 (triplet loss) mostra por que isso vale a pena.

---

## 3. Tensores e devices: o "numpy com GPU"

Um `torch.Tensor` é, para todos os efeitos, um array numpy com dois superpoderes:

1. Ele pode viver **na GPU**.
2. Ele **lembra as operações** feitas sobre ele para calcular gradientes
   (autograd).

Converter entre os dois mundos é trivial e aparece o tempo todo no projeto. Veja
em `torch_backend/classifier.py`:

```python
def _to_nchw(images: np.ndarray):
    import torch
    # (N, 28, 28) -> (N, 1, 28, 28): numpy vira tensor e ganha o eixo de canal
    return torch.from_numpy(images).unsqueeze(1)
```

- `torch.from_numpy(array)` — numpy → tensor (sem copiar memória).
- `.unsqueeze(1)` — insere uma dimensão na posição 1. É o equivalente ao
  `[..., None]` do numpy, mas note **onde**: no Keras o canal vai no fim
  (`(N,28,28,1)`); no PyTorch vai logo após o batch (`(N,1,28,28)`). Essa é a
  diferença NHWC vs NCHW, e esquecê-la é o erro nº 1 de quem vem do Keras.
- No caminho de volta: `.cpu().numpy()` — traz da GPU e converte pra numpy.

### O device

O projeto centraliza a escolha do dispositivo em `devices.py`:

```python
def resolve_torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Detalhe que confunde no começo: **na build ROCm, a GPU AMD aparece como `"cuda"`.**
A AMD reimplementou a mesma API — `torch.cuda.is_available()`, `x.to("cuda")` —
apontando para o HIP/ROCm. Então o *seu* código PyTorch é idêntico ao de quem tem
NVIDIA; só a instalação do `torch` é que muda. Para *saber* que é AMD, olhamos
`torch.version.hip` (veja `describe_torch()` em `devices.py`).

**A regra de ouro dos devices:** o modelo e os dados de uma mesma operação têm que
estar no **mesmo** device. Por isso, no loop de treino, você verá `xb.to(device)`
e `model.to(device)`. Se esquecer um, o PyTorch reclama com um erro do tipo
`Expected all tensors to be on the same device`.

---

## 4. Anatomia de um modelo: `nn.Module`

No Keras você empilha camadas numa lista. No PyTorch você define uma **classe**.
Compare o classificador (exercício 6) nos dois backends.

**Keras** (`tf_backend/classifier.py`):

```python
keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax"),
])
```

**PyTorch** (`torch_backend/models.py`):

```python
class CnnClassifier(nn.Module):
    def __init__(self, ...):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),  # note: informamos os canais de ENTRADA (1)
            nn.ReLU(),                         # ativação é uma "camada" separada
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 5 * 5, 128),  # precisamos calcular o 1600 nós mesmos
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),          # SEM softmax aqui (explico abaixo)
        )

    def forward(self, x):
        return self.classifier(self.features(x))
```

Quatro diferenças que ensinam muito:

1. **`__init__` vs `forward`.** No `__init__` você *declara* as peças (as camadas
   com pesos). No `forward` você *descreve o fluxo* dos dados por essas peças.
   Keras junta as duas coisas; PyTorch separa. A vantagem: no `forward` você pode
   usar `if`, loops, dois caminhos, o que quiser — é Python normal. (O exercício 7
   usa isso.)

2. **PyTorch pede os canais de entrada.** `nn.Conv2d(1, 32, 3)` = "entra 1 canal,
   sai 32". O Keras infere o 1 sozinho. Por isso o PyTorch é mais "verboso", mas
   também mais explícito.

3. **Ativação é uma camada.** `nn.ReLU()` é um objeto na sequência, não um
   argumento `activation=`. Mais peças, porém mais uniforme.

4. **Você calcula o tamanho do `Flatten`.** O `nn.Linear(1600, 128)` exige saber
   que, depois de duas convoluções 3×3 "valid" e dois poolings 2×2, a imagem 28×28
   virou 5×5 com 64 canais → 64·5·5 = 1600. A conta está comentada em `models.py`:
   `28 → 26 → 13 → 11 → 5`. O Keras faz essa conta por você; aqui é seu trabalho
   (e é um ótimo exercício mental sobre o que a rede está fazendo com o tamanho).

5. **Sem `softmax` na última camada.** O modelo sai com *logits* (números brutos).
   O motivo aparece na próxima seção: a loss de classificação do PyTorch já embute
   o softmax, por estabilidade numérica.

---

## 5. O loop de treino explícito (o coração do PyTorch)

Aqui está a maior mudança de mentalidade. No Keras, treinar é uma linha:

```python
model.fit(x_train, y_train, validation_split=0.1, epochs=3, batch_size=128)
```

No PyTorch, **você escreve o que o `fit` fazia por baixo.** Este é o trecho central
de `torch_backend/classifier.py`, anotado:

```python
model = CnnClassifier(...).to(device)                 # rede na GPU
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()                     # loss = logits + softmax + NLL

for epoch in range(config.epochs):
    model.train()                                     # modo treino (dropout ligado)
    for xb, yb in loader:                             # loader entrega batches
        xb, yb = xb.to(device), yb.to(device)         # dados na mesma GPU do modelo
        optimizer.zero_grad()                         # 1. zera gradientes antigos
        loss = criterion(model(xb), yb)               # 2. forward + calcula a loss
        loss.backward()                               # 3. backprop (preenche .grad)
        optimizer.step()                              # 4. atualiza os pesos
```

**Decore este ritmo de 4 passos — ele é 90% do PyTorch:**

1. `optimizer.zero_grad()` — os gradientes se **acumulam** por padrão; se você não
   zerar, o batch de agora soma no do anterior. (Esse acúmulo é proposital: dá pra
   simular batches grandes somando vários pequenos. Mas no caso comum, zere.)
2. `loss = criterion(model(xb), yb)` — o `model(xb)` dispara o `forward`; o
   resultado vai pra loss. Como tudo são tensores com autograd, o PyTorch montou
   silenciosamente o grafo de operações.
3. `loss.backward()` — percorre esse grafo de trás pra frente (a regra da cadeia
   da palestra!) e preenche o `.grad` de cada peso.
4. `optimizer.step()` — o otimizador usa esses `.grad` para dar um passo (Adam,
   no caso).

Dois detalhes de disciplina que o `fit` escondia:

- **`model.train()` vs `model.eval()`.** Camadas como `Dropout` e `BatchNorm` se
  comportam diferente em treino e em inferência. No Keras isso é automático; no
  PyTorch **você** avisa a rede em que modo ela está. Esquecer `model.eval()` na
  hora de avaliar é um bug clássico (dropout continua ligado e suas métricas ficam
  ruidosas).

- **`torch.no_grad()` na avaliação.** Quando você só quer prever, não precisa do
  grafo de gradientes — ele só gasta memória. Envolver a inferência em
  `with torch.no_grad():` desliga o autograd. Veja no fim do `classifier.py`:

  ```python
  model.eval()
  with torch.no_grad():
      logits = model(x_test.to(device))
      probabilities = torch.softmax(logits, dim=1).cpu().numpy()
  ```

  Note que **aqui** aplicamos o `softmax` manualmente — porque tiramos ele do
  modelo (a loss já cuidava dele no treino). Para *reportar probabilidades*, a
  gente coloca de volta.

### Por que o `DataLoader`

O `for xb, yb in loader` esconde outra peça PyTorch. Montamos assim:

```python
from torch.utils.data import DataLoader, TensorDataset
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=128, shuffle=True)
```

- `TensorDataset` embrulha tensores num objeto indexável (um "dataset").
- `DataLoader` fatia esse dataset em batches, embaralha a cada época
  (`shuffle=True`) e — em casos maiores — paraleliza o carregamento. É o análogo
  do que o `model.fit` fazia internamente com o `batch_size`.

---

## 6. Exercício 6 — o classificador, lado a lado

Juntando tudo, a mesma tarefa nos dois mundos:

| Etapa | Keras (`tf_backend`) | PyTorch (`torch_backend`) |
|---|---|---|
| Rede | `Sequential([...])` com softmax | `CnnClassifier(nn.Module)` com logits |
| Preparar dados | `x[..., None]` (NHWC) | `torch.from_numpy(x).unsqueeze(1)` (NCHW) |
| Configurar | `model.compile(...)` | criar `Adam` e `CrossEntropyLoss` |
| Treinar | `model.fit(...)` | o loop de 4 passos |
| Validação | `validation_split=0.1` | fatiar o array e avaliar você mesmo |
| Prever | `model.predict(x)` | `eval()` + `no_grad()` + `softmax` |

O resultado é **o mesmo** (~97-99% de acurácia no MNIST). O código PyTorch é mais
longo, mas cada linha é uma decisão explícita — e é exatamente essa visibilidade
que você quer quando um modelo *não* treina como esperado. Com `fit()`, quando algo
dá errado no meio, você não tem onde colocar um `print`.

Rode e compare:

```bash
python scripts/train_classifier.py --backend torch   # sua GPU AMD
python scripts/train_classifier.py --backend tf      # CPU aqui, mesmo resultado
```

---

## 7. Exercício 7 — triplet loss, onde PyTorch brilha

Este exercício é a melhor propaganda do loop explícito. A triplet loss não é uma
loss "de prateleira" — ela recebe **três** entradas (âncora, positivo, negativo) e
calcula:

$$\mathcal{L} = \text{média}\big(\max(d(a,p) - d(a,n) + \text{margem},\; 0)\big)$$

No Keras, encaixar isso no `model.fit` exige contorcionismo (uma subclasse de
`Model` reescrevendo o `train_step` — veja `tf_backend/embedding.py`, é bem mais
código). No PyTorch, como o loop já é seu, você só **escreve a fórmula**. De
`torch_backend/embedding.py`:

```python
for anchor, positive, negative in loader:        # o loader entrega TRIOS
    anchor = anchor.to(device)
    positive = positive.to(device)
    negative = negative.to(device)

    optimizer.zero_grad()
    emb_a = model(anchor)                         # passamos os três pela MESMA rede
    emb_p = model(positive)
    emb_n = model(negative)

    dist_ap = torch.sum((emb_a - emb_p) ** 2, dim=-1)   # distância âncora-positivo
    dist_an = torch.sum((emb_a - emb_n) ** 2, dim=-1)   # distância âncora-negativo
    loss = torch.clamp(dist_ap - dist_an + margin, min=0.0).mean()  # a fórmula!

    loss.backward()
    optimizer.step()
```

Repare como a matemática vira código quase literal:

- `torch.sum((a - b) ** 2, dim=-1)` é a distância euclidiana ao quadrado $d(\cdot)$.
- `torch.clamp(..., min=0.0)` é o $\max(\cdot, 0)$.
- `.mean()` é a média sobre o batch.
- **A mesma `model`** processa âncora, positivo e negativo — é isso que faz os três
  compartilharem os mesmos pesos (uma "rede siamesa"). No `forward`, tudo isso é só
  chamar `model(...)` três vezes; o autograd cuida de somar os gradientes dos três
  caminhos.

A rede de embedding (`EmbeddingNetwork` em `models.py`) termina com uma
normalização L2:

```python
def forward(self, x):
    embeddings = self.backbone(x)
    return nn.functional.normalize(embeddings, p=2, dim=1)  # joga na esfera unitária
```

Isso põe todo embedding sobre a esfera de raio 1 (norma = 1), o que estabiliza as
distâncias. É o equivalente da camada `UnitNormalization()` do Keras.

**Lição central:** quando a loss ou a arquitetura fogem do padrão "entra x, sai y,
compara com rótulo", o loop explícito do PyTorch deixa de ser custo e vira
vantagem. Você escreve a ideia matemática diretamente.

Rode:

```bash
python scripts/train_embedding.py --backend torch
```

E veja no terminal a acurácia do kNN sobre os embeddings — uma rede que **nunca viu
um rótulo** conseguindo separar os dígitos.

---

## 8. A parte que NÃO muda: avaliação em numpy

Um ponto pedagógico importante: depois que o modelo produz números
(probabilidades ou embeddings), **o framework some**. Todo o `evaluation.py` é
numpy + scikit-learn e é chamado igualzinho pelos dois backends:

- `knn_accuracy(...)` — usa `sklearn.neighbors.KNeighborsClassifier` sobre os
  embeddings.
- `plot_confusion_matrix`, `plot_error_gallery` — matplotlib.
- `plot_tsne` — `sklearn.manifold.TSNE` para projetar os 64-D em 2-D.
- `similarity_search` — só `np.linalg.norm` e `argsort`.

Por isso os backends devolvem sempre **numpy** (veja `results.py`): assim a
avaliação nunca precisa saber se o modelo era TF ou PyTorch. Essa separação
"treino específico do framework / avaliação genérica" é um bom hábito de arquitetura
para levar pra qualquer projeto de ML.

---

## 9. AMD + ROCm: o que aprendemos no setup

Notas práticas específicas da sua máquina (Radeon RX 9060 XT, RDNA4), porque isso
te pouparia horas:

- **Python.** TensorFlow e PyTorch não têm wheels para o Python 3.14 do sistema. O
  projeto usa um venv com **Python 3.12** (instalado via `pyenv`). O núcleo numpy
  roda em 3.14; os frameworks, não.
- **Instalar o PyTorch certo.** `pip install torch` te dá a build **CUDA**, que
  ignora a GPU AMD. O correto é o índice ROCm:
  ```bash
  pip install --index-url https://download.pytorch.org/whl/rocm6.4 torch
  ```
  O `rocm6.4` é o canal estável que suporta RDNA4 (gfx1200). A build instalada aqui
  foi `torch 2.9.1+rocm6.4`.
- **Cota do `/tmp`.** O wheel do torch tem ~4.5 GB e o pip descompacta em `/tmp`,
  que aqui é um tmpfs de ~7 GB → o install falha com
  `Errno 122: Cota da disco excedida`. Solução: apontar o temp pro disco antes:
  ```bash
  export TMPDIR="$PWD/.pip-tmp" && mkdir -p "$TMPDIR"
  ```
- **A GPU aparece como "cuda".** Já explicado na seção 3 — seu código não muda; use
  `torch.cuda.is_available()` e `.to("cuda")` normalmente.
- **Duas GPUs no sistema.** O ROCm enxerga a RX 9060 XT (`cuda:0`) **e** a Radeon
  integrada do Ryzen (`cuda:1`). O código usa a `cuda:0` (a discreta) por padrão;
  para garantir, exporte `HIP_VISIBLE_DEVICES=0`.
- **Aviso cosmético.** Você verá `amdgpu.ids: No such file or directory`. É só o
  ROCm não achando a tabela de nomes amigáveis das placas — não afeta o treino
  (por isso o `device_name` aparece como "AMD Radeon Graphics" genérico).
- **TensorFlow em AMD = CPU.** O wheel oficial é CUDA-only; o `tensorflow-rocm`
  atrasa muito e não cobre RDNA4. Então o backend TF deste projeto roda em CPU na
  sua máquina — mantido só como implementação de referência para comparar o
  *código*, não a velocidade.

---

## 10. Como rodar e experimentar

```bash
cd mnist-metric-lab
source .venv/bin/activate
export HIP_VISIBLE_DEVICES=0          # fixa a GPU discreta

# Exercício 6 — classificador
python scripts/train_classifier.py --backend torch
python scripts/train_classifier.py --backend torch --epochs 10   # treina mais

# Exercício 7 — embedding + kNN + t-SNE + busca por similaridade
python scripts/train_embedding.py --backend torch
python scripts/train_embedding.py --backend torch --triplets 100000 --epochs 5

# Benchmark (registra tempo, throughput e device de fato usado)
python scripts/benchmark.py --backends torch
```

As figuras (matriz de confusão, galeria de erros, t-SNE, similaridade) caem em
`outputs/`. Use `--no-plots` para pular a geração.

**Experimentos didáticos sugeridos** (mexer e observar):

1. No `classifier.py`, troque `model.train()`/`model.eval()` de lugar (ou remova) e
   veja as métricas ficarem ruidosas — entende na prática por que os modos existem.
2. Remova o `optimizer.zero_grad()` e observe o treino divergir — o acúmulo de
   gradiente em ação.
3. No exercício 7, aumente a `margin` (em `config.py`) de 0.5 para 1.0 e veja as
   "ilhas" do t-SNE se separarem mais.
4. Suba `--triplets` e `--epochs` no exercício 7 até a acurácia do kNN encostar na
   da CNN supervisionada do exercício 6.

---

## 10.5. Perguntas em aberto

O que ainda não sei e quero investigar — o estudo não acaba com este guia:

- **Por que meu `matmul` de teste deu só ~5 TFLOP/s?** A placa deveria fazer bem
  mais em FP32. É overhead de kernel a frio, falta de warmup, ou limite real do
  ROCm nessa RDNA4? Preciso medir com warmup e batches maiores.
- **Mixed precision funciona bem no ROCm?** `torch.autocast` + `GradScaler`
  aceleram em NVIDIA; vale testar ganho e estabilidade na 9060 XT.
- **Como o grafo de autograd é montado?** Entendo o "o quê", não o "como". Quero
  destrinchar `requires_grad` e o grafo dinâmico.
- **Triplets semi-hard.** Escolher negativos difíceis em vez de aleatórios — tenho
  o ponto exato de código onde isso entra (`torch_backend/embedding.py`).

## 11. Roteiro de estudo

Para consolidar PyTorch a partir daqui, em ordem de retorno sobre o esforço:

1. **Tutorial oficial "Learn the Basics"** — <https://pytorch.org/tutorials/beginner/basics/intro.html>.
   Cobre exatamente tensores → datasets → `nn.Module` → autograd → loop de treino,
   que são as seções 3 a 5 deste guia.
2. **Autograd a fundo** — entenda `requires_grad`, `.backward()` e o grafo dinâmico.
   É o que diferencia PyTorch de "numpy com GPU".
3. **Reescreva um exercício antigo do minicurso** (ex.: o California Housing do
   exercício 2) como uma pequena rede em PyTorch, só para praticar o loop.
4. **`torchvision`** — datasets e `transforms` prontos; substituiria nosso
   `data.py` num projeto de imagens de verdade.
5. **Mineração de triplets semi-hard** (o "desafio dos campeões" do notebook):
   escolher negativos difíceis em vez de aleatórios. Com o loop explícito do
   exercício 7, você tem exatamente o ponto de código onde isso entra — é o passo
   natural para transformar o brinquedo didático na técnica da FaceNet.

E o mais importante: **este repositório é seu material de estudo.** Abra os dois
`embedding.py` lado a lado, rode com `print`s no meio do loop, quebre coisas de
propósito. A vantagem do PyTorch é justamente que dá pra fazer isso.
