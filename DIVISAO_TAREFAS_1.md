# BioPose — Divisão Enxuta, Paralela e Viável em 48h (`P1`, `P2`, `P3`)

> **Objetivo desta revisão:** Preservar a regra do time (**todos participam de Dados, Deep Learning e Aplicação + Anel de Review & Test**), mas **cortar a complexidade extra fora da disciplina** (Azure, Ray Serve, PostgreSQL, RAG, Modelo 2 de IMC e Google Calendar/Tasks) para entregar com excelência os **4 entregáveis obrigatórios do edital até domingo**:
> 1. **Jupyter Notebook executável** (relatório técnico completo + análise de casos de falha);
> 2. **Comparação de $\ge 3$ modelos no mesmo conjunto de teste** (incluindo baseline simples);
> 3. **Interface Gradio ou Streamlit (`app.py`)** testada com entradas novas fora do dataset;
> 4. **`README.md` documentado + `slides.pdf`** no repositório público.

---

## 1. Governança Enxuta e Anel de Review & Test

Mantemos os 3 líderes fiscalizadores e o anel cíclico de revisão de PRs, agora focados diretamente nos entregáveis avaliados pelo Prof. Silvan:

- **$P_1$ (Matheus) — Líder de Dados, Extração de Pose & Transformer:** Padroniza o contrato do tensor temporal $X \in \mathbb{R}^{T \times F}$, o pipeline de normalização dos keypoints e a arquitetura `PoseTransformerEncoder`.
- **$P_2$ (Maria Clara) — Líder de Baselines Sequenciais & Documentação:** Padroniza o protocolo experimental justo (mesmo split treino/val/teste), treina `TemporalStatsMLP` (Baseline) + `BiGRUClassifier` e lidera o `README.md`.
- **$P_3$ (Daniel) — Líder de Avaliação Crítica, Interface & Apresentação:** Padroniza o *Data Augmentation* temporal, a análise comparativa + matriz de confusão + estudo de casos de falha no Notebook, a interface `app.py` (Gradio/Streamlit) e os `slides.pdf`.

```mermaid
flowchart LR
    P1["P1 (Matheus)"] -->|Revisa e Testa| P3["P3 (Daniel)"]
    P3["P3 (Daniel)"] -->|Revisa e Testa| P2["P2 (Maria Clara)"]
    P2["P2 (Maria Clara)"] -->|Revisa e Testa| P1["P1 (Matheus)"]
```

---

## 2. Contrato Único para Trabalho 100% Paralelo

Para ninguém ficar travado esperando o outro:

1. **Formato padrão de cada amostra no dataset (`data/processed/biopose_dataset.pt`):**
   - `X`: tensor `float32` de formato `[N, T, F]` (ex.: `T = 32` frames por repetição/janela; `F` features normalizadas de pose + velocidades/ângulos, sem salvar imagem bruta);
   - `y`: tensor `int64` de formato `[N]` com os 6 rótulos (`0: squat_correto`, `1: squat_erro`, `2: curl_correto`, `3: curl_erro`, `4: pushup_correto`, `5: pushup_erro`);
   - `subject_or_video_id`: identificador do vídeo/pessoa de origem para garantir **split Treino / Validação / Teste sem vazamento de frames vizinhos**.
2. **Assinatura única de todos os modelos PyTorch (`src/architectures.py`):**
   - Entrada: `x` com shape `[batch_size, T, F]`;
   - Saída: `logits` com shape `[batch_size, 6]`.
   Assim, `BaselineMLP`, `BiGRU` e `PoseTransformer` rodam exatamente no **mesmo laço de treino e avaliação** no Notebook e qualquer um deles pode ser carregado direto pela interface `app.py`!

---

## 3. Tarefas por Integrante (Pesos Iguais em Dados, DL e Entrega)

### $P_1$ (Matheus) — Extração de Pose, Agachamento & Modelo Transformer
**Revisa e testa:** entregas de **$P_3$**

| Frente | O que $P_1$ entrega |
| :--- | :--- |
| **1. Dataset (Agachamento + Pipeline)** | • Reúne/grava os vídeos de **Agachamento** (`squat_correto` e `squat_erro`).<br>• Implementa `src/pose_extractor.py`: extrai keypoints (`YOLO-pose` ou `MediaPipe Pose`), centraliza no quadril, normaliza pelo tronco, corta/reamostra em janelas de $T$ frames e gera o dataset unificado dos 3 exercícios com split sem vazamento. |
| **2. Deep Learning (Modelo 3)** | • Implementa e treina o **`PoseTransformerEncoder`** (`nn.TransformerEncoder` com projeção linear + *positional embedding* aprendido + *mean pooling*) sobre as sequências $T \times F$.<br>• Redige no Notebook as seções Markdown de **Problema, Dataset, Pré-processamento e Arquitetura Transformer**. |
| **3. Interface & Demo** | • Implementa a função de inferência em vídeo corrido com desenho do esqueleto anatômico colorido (verde = execução limpa / vermelho = compensação detectada) usada pelo `app.py`. |

---

### $P_2$ (Maria Clara) — Rosca Direta, Baseline MLP + BiGRU & README
**Revisa e testa:** entregas de **$P_1$**

| Frente | O que $P_2$ entrega |
| :--- | :--- |
| **1. Dataset (Rosca Direta + EDA)** | • Reúne/grava os vídeos de **Rosca Direta** (`curl_correto` e `curl_erro` com roubo de tronco/ombro ou meia amplitude).<br>• Gera os gráficos exploratórios do dataset no Notebook (distribuição de amostras por classe, divisão treino/val/teste e visualização das trajetórias angulares). |
| **2. Deep Learning (Modelos 1 e 2)** | • Implementa e treina o **Modelo 1 — Baseline Simples (`TemporalStatsMLP`)** sobre estatísticas agregadas da janela (média, desvio, mín, máx).<br>• Implementa e treina o **Modelo 2 — Rede Recorrente (`BiGRUClassifier`)** com `AdamW` e *gradient clipping*, gerando as curvas de perda e acurácia por época e redigindo o Markdown dessas seções. |
| **3. Repositório & Documentação** | • Escreve o **`README.md` oficial** exigido pelo edital (descrição do problema, dataset, tabela comparativa dos modelos, resultados principais, link de dados/pesos se necessário e passo a passo para rodar o Notebook e a interface). |

---

### $P_3$ (Daniel) — Flexão/Desenvolvimento, Augmentation, Avaliação Crítica, Interface & Slides
**Revisa e testa:** entregas de **$P_2$**

| Frente | O que $P_3$ entrega |
| :--- | :--- |
| **1. Dataset (Flexão/Desenv. + Augmentation)** | • Reúne/grava os vídeos de **Flexão ou Desenvolvimento** (`pushup_correto` e `pushup_erro`).<br>• Implementa o **Data Augmentation temporal** (`flip_idx` trocando articulações esquerda/direita + jitter gaussiano) e roda o experimento de ablação (com vs. sem augmentation). |
| **2. Deep Learning (Avaliação & Casos de Falha)** | • Consolida a **Avaliação Comparativa no Conjunto de Teste** no Notebook: tabela unificada (Acurácia e Macro-F1 dos Modelos 1, 2 e 3), **Matriz de Confusão** do modelo campeão e **Análise Crítica dos Casos de Falha** (mostrando exemplos reais onde o modelo errou e discutindo se o erro veio de oclusão na pose ou ambiguidade do movimento). |
| **3. Interface (`app.py`) & `slides.pdf`** | • Constrói a **interface interativa em Gradio ou Streamlit (`app.py`)**: upload de vídeo novo ou webcam -> roda o modelo vencedor -> exibe exercício, contagem limpa vs. roubo, probabilidades e feedback técnico de correção postural.<br>• Monta os **Slides da apresentação (`slides.pdf`)** cobrindo todos os tópicos exigidos no edital e grava/separa 3 vídeos inéditos (fora do dataset) para a demo ao vivo em sala. |

---

## 4. Cronograma de Guerra — 48 Horas (Sexta, Sábado e Domingo)

| Período | Meta Principal | Entregas Concretas |
| :--- | :--- | :--- |
| **Sexta (Hoje)** | **Fechar Escopo + Coleta dos Vídeos + Extrator Base** | • Alinhar este escopo enxuto entre $P_1$, $P_2$ e $P_3$.<br>• Cada integrante reúne/grava os vídeos do seu exercício (correto vs. erro) + 1 vídeo extra inédito separado só para a demo.<br>• $P_1$ sobe `src/pose_extractor.py` e valida extração de um vídeo de teste. |
| **Sábado Manhã** | **Dataset `.pt` Fechado + Esqueleto de Código** | • Processar todos os vídeos dos 3 exercícios gerando o tensor unificado `(X, y)` com split treino/val/teste.<br>• $P_3$ entrega função de *Data Augmentation* temporal (`flip_idx` + ruído). |
| **Sábado Tarde/Noite** | **Treino Paralelo dos Modelos + Protótipo da Interface** | • $P_2$ treina **Baseline MLP** e **BiGRU**.<br>• $P_1$ treina **PoseTransformerEncoder**.<br>• $P_3$ sobe a interface **`app.py` (Gradio/Streamlit)** já integrada ao pipeline de extração. |
| **Domingo Manhã** | **Unificação do Notebook + Análise de Falhas** | • Juntar todo o código e gráficos no `BioPose_Notebook.ipynb` e rodar do início ao fim (*Restart & Run All*).<br>• $P_3$ gera tabela comparativa final no teste, Matriz de Confusão e escreve a análise detalhada dos casos de falha. |
| **Domingo Tarde** | **README, Slides PDF, Review Final & Entrega** | • $P_2$ finaliza o `README.md` com os números reais do teste e instruções.<br>• $P_3$ exporta `slides.pdf` para o repositório.<br>• Todos testam o `app.py` com vídeos inéditos, revisam o repositório público e enviam o link no SIGAA! |
