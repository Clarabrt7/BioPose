# BioPose — Proposta Técnica Ajustada ao Edital (IMD1114 — Aprendizado Profundo)

> **Diagnóstico Biomecânico Automático de Exercícios de Musculação em Vídeo via Sequências Temporais de Keypoints, Comparação de Arquiteturas de Deep Learning (Baseline MLP vs. BiGRU vs. Transformer Encoder) e Interface Interativa com Privacidade por Design.**

---

## 0. Por que este ajuste de escopo? (Alinhamento com o Edital Oficial e Prazo)

Revisando o edital oficial do projeto (`Projeto_Final_-_Aprendizado_Profundo_-_2026.2.pdf`) e o repositório da disciplina do Prof. Silvan, identificamos três pontos decisivos para garantir nota máxima dentro do prazo de entrega:

1. **Diferenciação obrigatória do material de aula:** No repositório da disciplina (`apps/landmarks/MediaPipe Applications.ipynb`), **já existe um contador de agachamentos baseado em ângulo geométrico ($\arccos$) e máquina de estados**. Como o edital proíbe repetir tarefas já realizadas nos notebooks da disciplina e exige **treinamento de pesos sobre o próprio dataset**, o núcleo do BioPose **não pode ser apenas contagem geométrica**: ele passa a ser o **treinamento e comparação de redes neurais profundas sobre séries temporais de pose** para classificar o exercício e diagnosticar compensações biomecânicas (*"roubo"*).
2. **Foco total nos 4 entregáveis que valem nota no edital:**
   - **Jupyter Notebook executável** funcionando como relatório técnico completo (dados, pré-processamento, treinamento, avaliação comparativa e análise crítica dos casos de falha);
   - **Comparação de pelo menos 3 modelos/configurações no mesmo conjunto de teste**, incluindo um **baseline simples**;
   - **Interface interativa em Gradio ou Streamlit** (`app.py`) permitindo enviar entradas novas (fora do dataset) ao modelo treinado;
   - **README documentado + Slides da apresentação em PDF** no repositório público do GitHub.
3. **Corte de infraestrutura fora do escopo da disciplina:** Componentes de engenharia externa não cobrados no edital (cluster Ray Serve, VM na Azure, Docker, PostgreSQL, RAG vetorial, Modelo 2 de ficha por IMC e integração Google Calendar/Tasks) foram removidos do MVP para viabilizar uma entrega **100% funcional, treinada, avaliada e testada até domingo**.

---

## 1. Problema Real e Tarefa de Deep Learning

Em academias de musculação, um único instrutor de salão precisa acompanhar dezenas de alunos simultaneamente. Sem supervisão contínua em cada série:
- **Compensações posturais e "roubos" biomecânicos** — como meia amplitude no agachamento, impulso de tronco/ombro na rosca direta ou desalinhamento lombar/quadril na flexão e no desenvolvimento — passam despercebidos e elevam o risco de lesões articulares;
- **Contadores geométricos simples falham na qualidade do movimento** — medir apenas um ângulo isolado não captura a coordenação temporal entre múltiplas articulações ao longo da fase excêntrica e concêntrica.

### Tarefa Formulada
Dado um vídeo curto (ou janela temporal extraída de uma série) contendo a execução de um exercício, o sistema extrai os *keypoints* anatômicos 2D frame a frame, descarta a imagem bruta (**Privacidade por Design**) e alimenta uma rede neural profunda temporal $f_\theta: \mathbb{R}^{T \times F} \to \Delta^{C-1}$ que classifica simultaneamente **qual exercício está sendo executado** e **se a biomecânica está correta ou apresenta compensação/erro postural**.

---

## 2. Dataset e Pré-Processamento (Privacidade e Invariância)

### 2.1. Classes Monitoradas ($C = 6$ classes)
Três exercícios clássicos trabalhados de forma paralela pelos integrantes, cada um com execução limpa vs. execução com falha/compensação:

1. `squat_correto` — Agachamento livre com profundidade adequada e tronco estável;
2. `squat_erro` — Agachamento com amplitude curta ou inclinação excessiva do tronco/joelhos;
3. `curl_correto` — Rosca direta com cotovelo estabilizado junto ao tronco e amplitude completa;
4. `curl_erro` — Rosca direta com *"roubo"* (impulso de tronco/avanço de ombro) ou repetição parcial;
5. `pushup_correto` *(ou `press_correto`)* — Flexão de braços / Desenvolvimento com alinhamento articular e amplitude completa;
6. `pushup_erro` *(ou `press_erro`)* — Desalinhamento de quadril/coluna ou amplitude reduzida.

### 2.2. Origem dos Dados e Divisão Sem Vazamento (*Data Leakage*)
- **Composição:** Combinação documentada de vídeos públicos de exercícios (*datasets* abertos de *fitness/workout* + gravações autorais dos integrantes em diferentes ângulos, distâncias e iluminações).
- **Divisão Treino / Validação / Teste:** Feita **por vídeo/sujeito inteiro** (nunca sorteando janelas vizinhas do mesmo vídeo entre treino e teste), garantindo avaliação honesta de generalização. Vídeos inéditos adicionais ficam reservados exclusivamente para demonstração ao vivo na interface durante a apresentação.

### 2.3. Pipeline de Pré-Processamento Temporal
1. **Extração de Keypoints:** Uso de `YOLO-pose` (17 keypoints COCO) ou `MediaPipe Pose` frame a frame para obter coordenadas $(x_k, y_k)$ e confiança $c_k$, descartando os pixels da imagem original.
2. **Normalização Espacial Invariante:**
   - **Translação:** Centralização da pose na origem subtraindo o ponto médio do quadril: $\tilde{p}_k = p_k - p_{\text{quadril}}$;
   - **Escala:** Divisão pelo comprimento do tronco (distância entre o centro dos ombros e o centro dos quadris), tornando as coordenadas invariantes à distância da câmera e à estatura do aluno.
3. **Features Cinemáticas e Janelamento ($T \times F$):**
   - Reamostragem/padronização de cada repetição ou janela deslizante para $T$ passos temporais fixos (ex.: $T = 32$ ou $48$ frames);
   - Vetor de features $F$ por frame combinando coordenadas normalizadas das articulações relevantes, velocidades $(\Delta \tilde{x}, \Delta \tilde{y})$ e ângulos articulares auxiliares (joelho, quadril, cotovelo, ombro, tronco).
4. **Data Augmentation Temporal (no Treino):**
   - Espelhamento horizontal anatômico trocando índices esquerdos e direitos (`flip_idx`);
   - Ruído gaussiano leve nas coordenadas (simulando jitter do detector) e pequena variação de escala temporal (*time warping* / reamostragem).

---

## 3. Arquitetura do Sistema

```mermaid
flowchart LR
    V["Vídeo / Webcam<br/>(Entrada Nova)"] --> EXT["Extração de Pose + Normalização<br/>(Keypoints sem salvar imagem)"]
    EXT --> WIN["Janelamento Temporal<br/>Tensor X (T x F)"]

    subgraph DL["Modelos Comparados no Mesmo Conjunto de Teste (PyTorch)"]
        M1["1. Baseline Simples: MLP<br/>(Estatísticas agregadas da janela)"]
        M2["2. Rede Recorrente: BiGRU<br/>(Modelagem sequencial frame a frame)"]
        M3["3. Transformer Encoder Temporal<br/>(Self-Attention + Positional Embedding)"]
    end

    WIN --> DL
    DL --> BEST["Melhor Modelo Escolhido<br/>(Justificado pelas Métricas)"]
    BEST --> UI["Interface Gradio / Streamlit<br/>Esqueleto + Contagem + Diagnóstico Postural"]
```

---

## 4. Comparação Obrigatória de Modelos e Métricas

Seguindo o edital (comparar **pelo menos 3 modelos ou configurações no mesmo conjunto de teste, incluído um baseline simples**), avaliaremos sob as mesmas divisões e sementes:

1. **Modelo 1 — Baseline Simples (`TemporalStatsMLP`):**
   - Resume a janela $T \times F$ em estatísticas globais (média, desvio padrão, mínimo e máximo de cada feature ao longo do tempo, gerando um vetor $4F$) seguido de um MLP com `Linear -> ReLU -> Dropout -> Linear`. Verifica até onde vai um classificador sem ordem temporal explícita.
2. **Modelo 2 — Rede Neural Recorrente (`BiGRUClassifier`):**
   - Camadas `nn.GRU` bidirecionais (`batch_first=True`) processando a trajetória completa $T \times F$, com *gradient clipping*, regularização `Dropout` e cabeça linear de classificação sobre os estados ocultos.
3. **Modelo 3 — Transformer Temporal (`PoseTransformerEncoder`):**
   - Projeção linear dos frames para `d_model`, soma com *positional embedding* aprendido, blocos `nn.TransformerEncoderLayer` (*self-attention* multi-cabeça entre instantes da repetição), *mean pooling* temporal e camada linear para as $C$ classes.
4. **Ablação Adicional:** Impacto do *Data Augmentation* temporal (`flip_idx` + jitter) na generalização do melhor modelo.

### Métricas e Análise Crítica no Notebook
- **Quantitativas:** Acurácia global, Macro F1-Score, Precisão/Revocação por classe e **Matriz de Confusão** no conjunto de teste;
- **Qualitativas (Casos de Falha):** Inspeção visual das sequências que o modelo errou no teste — diferenciando quando o erro veio de **oclusão/falha do extrator de pose** (ex.: câmera frontal escondendo perfil de tronco) vs. **ambiguidade na fronteira do classificador** (ex.: repetição limítrofe entre amplitude boa e parcial).

---

## 5. Interface e Entregáveis Finais no Repositório

Estrutura enxuta e 100% aderente ao edital:

```text
BioPose/
├── README.md                  # Problema, dataset, modelo vencedor, resultados e instruções de uso
├── BioPose_Notebook.ipynb     # Relatório técnico executável completo (dados, 3 modelos, métricas e falhas)
├── app.py                     # Interface interativa (Gradio/Streamlit) para testar vídeos novos/webcam
├── requirements.txt           # Dependências enxutas (torch, ultralytics/mediapipe, gradio, scikit-learn...)
├── slides.pdf                 # Apresentação em PDF para a defesa em sala
├── models/                    # Pesos leves do melhor modelo treinado (.pt) — ou link no README se grande
└── src/                       # Funções modulares compartilhadas entre o Notebook e o app.py
    ├── pose_extractor.py      # Extração de keypoints e normalização invariante (sem salvar PII/frames)
    └── architectures.py       # Definições PyTorch: Baseline MLP, BiGRU e PoseTransformerEncoder
```

### Funcionamento da Interface (`app.py`) na Apresentação
Durante a apresentação em sala, o grupo abrirá a interface Gradio/Streamlit localmente e enviará **vídeos novos gravados fora do dataset (ou captura via webcam)**:
- A tela exibirá o vídeo com o esqueleto anatômico sobreposto (verde em execução limpa, vermelho/alerta quando detectar compensação), probabilidades preditas pelo modelo campeão, contagem de repetições limpas vs. com "roubo" e uma **orientação biomecânica direta de correção** correspondente à falha detectada.
