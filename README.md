# Análise de Sentimentos em Reviews de Hotéis

Projeto de Processamento de Linguagem Natural (UBI). O projeto:

1. junta três datasets públicos de reviews de hotéis (Booking, CrawlFeeds e TripAdvisor) num único dataset de sentimentos;
2. treina e compara vários classificadores: Regressão Logística, SVM linear e Naive Bayes sobre TF-IDF, e um transformer (DistilRoBERTa);
3. recolhe as reviews de um hotel real na Booking.com;
4. classifica essas reviews com o modelo treinado;
5. envia as negativas e as neutras à API do Gemini, que gera um relatório para a gestão do hotel.

```
datasets (Hugging Face) ──► data_processing.py ──► train_*.py ──► compare_models.py
                                                        │
                                            models/bert_distilroberta-base
                                                        │
Booking.com ──► scrape_booking_reviews.py ──► classify_scrapped.py ──► generate_report.py ──► reports/
```

---

## Índice

- [Estrutura do projeto](#estrutura-do-projeto)
- [Instalação](#instalação)
- [Utilização passo a passo](#utilização-passo-a-passo)
  - [1. Descarregar os datasets](#1-descarregar-os-datasets)
  - [2. Criar o dataset unificado](#2-criar-o-dataset-unificado)
  - [3. Treinar os modelos clássicos](#3-treinar-os-modelos-clássicos)
  - [4. Treinar o transformer (Google Colab)](#4-treinar-o-transformer-google-colab)
  - [5. Comparar os modelos](#5-comparar-os-modelos)
  - [6. Recolher as reviews de um hotel](#6-recolher-as-reviews-de-um-hotel)
  - [7. Classificar as reviews recolhidas](#7-classificar-as-reviews-recolhidas)
  - [8. Gerar o relatório para a gestão](#8-gerar-o-relatório-para-a-gestão)
- [Decisões e detalhes técnicos](#decisões-e-detalhes-técnicos)
- [Limitações](#limitações)
- [Problemas frequentes](#problemas-frequentes)

---

## Estrutura do projeto

```
projeto_PLN/
├── descarregar_dataset.py      # descarrega os 3 datasets do Hugging Face
├── data_processing.py          # junta e limpa os datasets → dataset unificado
├── common.py                   # código partilhado pelos scripts de treino
├── train_logreg.py             # TF-IDF + Regressão Logística
├── train_svm.py                # TF-IDF + SVM linear (LinearSVC)
├── train_naive_bayes.py        # TF-IDF + Multinomial Naive Bayes
├── train_bert.py               # fine-tuning de um transformer (Colab/GPU)
├── compare_models.py           # tabela e gráfico com todos os modelos
├── scrape_booking_reviews.py   # recolhe as reviews de um hotel na Booking.com
├── classify_scrapped.py        # classifica as reviews recolhidas com o BERT
├── generate_report.py          # relatório para a gestão (API do Gemini)
├── requirements.txt
├── .env                        # chave da API do Gemini (NÃO vai para o Git)
│
├── data/
│   ├── raw/                    # datasets originais (criado pelo passo 1)
│   ├── processed/              # hotel_reviews_sentiment.csv (passo 2)
│   ├── splits/                 # split.csv: treino/validação/teste, comum a todos os modelos
│   ├── scrapped/               # reviews recolhidas: <Nome do Hotel>[_<língua>].csv
│   ├── classified/             # reviews recolhidas + previsão do modelo
│   └── negative_neutral/       # só as reviews negativas e neutras
│
├── models/                     # modelos treinados (.joblib e pasta do BERT)
├── results/
│   ├── 3class/<modelo>/        # métricas, matriz de confusão, erros, palavras mais relevantes
│   └── binary/<modelo>/        # o mesmo para a versão negativo vs positivo
└── reports/                    # relatórios gerados: <Nome do Hotel>_<AAAA-MM-DD>.md
```

---

## Instalação

São precisos o **Python 3.10 ou mais recente** (testado com 3.13) e cerca de **3 GB livres** para os datasets e os modelos.

### 1. Criar e ativar o ambiente virtual

```powershell
python -m venv venv
venv\Scripts\activate          # Windows (PowerShell)
# source venv/bin/activate     # Linux / macOS
```

### 2. Instalar as dependências

```powershell
python -m pip install -r requirements.txt
```

O `requirements.txt` deve ter, pelo menos:

```
pandas
pyarrow
scikit-learn
matplotlib
joblib
huggingface_hub
torch
transformers
accelerate
playwright
google-genai
```

### 3. Instalar o Chromium para o scraper (passo à parte)

> ⚠️ **Importante:** o `pip install playwright` instala só a biblioteca Python, **não instala o browser**. O scraper precisa de um Chromium próprio, que se descarrega à parte, **uma única vez**:
>
> ```powershell
> python -m playwright install chromium
> ```
>
> São cerca de 150 MB. Sem este passo, o `scrape_booking_reviews.py` falha com um erro do tipo `Executable doesn't exist ... Looking for Chromium`. Se mudares de ambiente virtual ou de computador, tens de o repetir.

### 4. Chave da API do Gemini (só para o relatório)

1. Cria uma chave em <https://aistudio.google.com/apikey>.
2. Cria um ficheiro `.env` na raiz do projeto com esta linha:

   ```
   GEMINI_API_KEY=a_tua_chave
   ```
3. Confirma que o `.env` está no `.gitignore`. **Nunca** publiques a chave.

### `.gitignore` recomendado

```
venv/
.env
__pycache__/
data/raw/
data/processed/
models/
*.joblib
```

---

## Utilização passo a passo

Todos os comandos correm a partir da raiz do projeto, com o `venv` ativo.

### 1. Descarregar os datasets

```powershell
python descarregar_dataset.py
```

Descarrega do Hugging Face para `data/raw/`:

| Dataset | Pasta | Escala da nota |
|---|---|---|
| `Booking-com/accommodation-reviews` | `booking_reviews_data/` | 1–10 |
| `crawlfeeds/Booking-Hotel-Reviews-Dataset` | `crawlfeeds_booking_reviews_data/` | 1–10 |
| `argilla/tripadvisor-hotel-reviews` | `tripadvisor_hotel_reviews_data/` | 1–5 |

Se uma pasta já tiver ficheiros, esse dataset não é descarregado outra vez.

### 2. Criar o dataset unificado

```powershell
python data_processing.py
python data_processing.py --force    # para recriar
```

Gera `data/processed/hotel_reviews_sentiment.csv`, com uma linha por review e estas colunas principais:

| Coluna | Descrição |
|---|---|
| `review_id` | id estável (fonte + hash do texto) |
| `source` | `booking`, `crawlfeels` ou `tripadvisor` |
| `text` | texto final: título + parte positiva + parte negativa |
| `rating`, `rating_scale`, `rating_norm` | nota original, escala (5 ou 10) e nota normalizada para [0, 1] |
| `label`, `label_id` | `negative` (0), `neutral` (1) ou `positive` (2) |

**Como se atribui a classe a partir da nota:**

| Escala | negative | neutral | positive |
|---|---|---|---|
| 1–5 (TripAdvisor) | 1–2 | 3 | 4–5 |
| 1–10 (Booking) | 1–4 | 5–6 | 7–10 |

Se os ficheiros tiverem outros nomes, ajusta o dicionário `RAW_FILES` no topo do script. Aceita padrões com `*`.

### 3. Treinar os modelos clássicos

```powershell
python train_logreg.py
python train_svm.py
python train_naive_bayes.py
```

Opções comuns a todos:

| Opção | Efeito |
|---|---|
| `--binary` | só negativo vs positivo (sem neutras) |
| `--quick` | não procura o hiperparâmetro (mais rápido) |
| `--max-per-class N` | máximo de exemplos de treino por classe (por omissão 60 000) |
| `--resplit` | recria o split (só se mudares o dataset processado) |

- **Split:** o primeiro script que correres cria o `data/splits/split.csv` (70/15/15, estratificado por classe e fonte). **Todos os modelos, incluindo o BERT, usam esse mesmo split**, por isso a comparação é justa.
- **Resultados:** cada modelo grava em `results/3class/<modelo>/`:
  - `metrics.json`: accuracy, precision, recall e F1 (macro e por classe);
  - `report.txt`: relatório por classe e por fonte;
  - `cm.png`: matriz de confusão normalizada;
  - `top_features.txt`: palavras e bigramas com mais peso em cada classe;
  - `errors_sample.csv`: 200 erros, para análise qualitativa.
- **Modelo treinado:** fica em `models/<modelo>.joblib` (pipeline TF-IDF + classificador).

### 4. Treinar o transformer (Google Colab)

O fine-tuning precisa de GPU. Num portátil só com CPU demoraria muitas horas.

1. No Colab, escolhe **Runtime → Change runtime type → T4 GPU**.
2. Envia para o Colab: `common.py`, `train_bert.py`, `data/processed/` e `data/splits/`. Envia a pasta `splits` para o BERT usar o mesmo teste que os outros modelos.
3. Corre:

   ```python
   !pip install -q transformers accelerate
   !python train_bert.py                                   # distilroberta-base, ~40–60 min
   !python train_bert.py --max-per-class 5000 --epochs 1   # teste rápido
   !python train_bert.py --model xlm-roberta-base          # multilingue (ver Limitações)
   ```
4. Descarrega e copia para o projeto local:
   - `models/bert_distilroberta-base/` → `models/`
   - `results/3class/bert_distilroberta-base/` → `results/3class/`

O desequilíbrio das classes é tratado de duas formas: com um limite de exemplos por classe (20 000 por omissão) e com cross-entropy ponderada. O script fica com a melhor época, escolhida pela macro-F1 na validação.

### 5. Comparar os modelos

```powershell
python compare_models.py
python compare_models.py --binary
```

Lê todos os `results/3class/*/metrics.json` e grava, em `results/3class/`:
- `comparison.csv`: todas as métricas;
- `comparison.md`: tabela resumida, pronta para o relatório;
- `comparison.png`: gráfico com a macro-F1 e o recall de cada classe.

Inclui sempre a referência trivial "prever sempre a classe maioritária". Mostra porque é que a accuracy sozinha engana com classes desequilibradas.

### 6. Recolher as reviews de um hotel

> Requer o Chromium do Playwright: ver [Instalação, passo 3](#3-instalar-o-chromium-para-o-scraper-passo-à-parte).

```powershell
# só as reviews escritas em inglês (recomendado: os modelos foram treinados em inglês)
python scrape_booking_reviews.py "https://www.booking.com/hotel/pt/santa-eufemia.pt-pt.html" --lang en

# todas as línguas
python scrape_booking_reviews.py "https://www.booking.com/hotel/pt/santa-eufemia.pt-pt.html"
```

| Opção | Efeito |
|---|---|
| `--lang en [pt ...]` | só reviews escritas nessas línguas |
| `--headless` | sem janela visível (a Booking pode bloquear) |
| `--out caminho.csv` | outro ficheiro de saída |

**Como funciona:**
1. O script abre a página num Chromium real, que passa a verificação em JavaScript da Booking. Um simples `requests` é bloqueado.
2. Recusa os cookies não essenciais e clica em "Ler todos os comentários".
3. Apanha o pedido interno GraphQL (`ReviewList`) que a página faz e repete-o de 25 em 25 reviews, com uma pausa entre pedidos.

Podes colar o link completo, com os parâmetros de pesquisa. O resultado fica em `data/scrapped/<Nome do Hotel>[_<línguas>].csv`.

**Não são guardados** o nome nem a foto dos hóspedes. São guardados: data, nota, título, texto positivo, texto negativo, língua, país, tipo de hóspede, quarto, datas da estadia e resposta do hotel.

### 7. Classificar as reviews recolhidas

```powershell
python classify_scrapped.py                                              # todos os CSV de data/scrapped
python classify_scrapped.py "data/scrapped/Santa Eufémia Covilhã Hotel_en.csv"
python classify_scrapped.py --model models/bert_xlm-roberta-base         # outro modelo
```

Usa o modelo de `models/bert_distilroberta-base`. Antes de classificar, limpa e junta o título e os textos da mesma forma que o `data_processing.py`. Grava:

| Ficheiro | Conteúdo |
|---|---|
| `data/classified/<ficheiro>_classified.csv` | todas as reviews + previsão, confiança e probabilidade de cada classe |
| `data/negative_neutral/<ficheiro>_negative.csv` | só as negativas, ordenadas pela confiança |
| `data/negative_neutral/<ficheiro>_neutral.csv` | só as neutras |

As reviews sem texto (só nota) não são classificadas e ficam com `pred_label = no_text`. No fim, o script mostra uma tabela que cruza a previsão do modelo com a classe que a nota da Booking daria.

### 8. Gerar o relatório para a gestão

> Requer a chave da API no `.env`: ver [Instalação, passo 4](#4-chave-da-api-do-gemini-só-para-o-relatório).

```powershell
python generate_report.py                                  # todos os hotéis em data/negative_neutral
python generate_report.py "Santa Eufémia Covilhã Hotel_en"
python generate_report.py --dry-run                        # grava o prompt sem chamar a API
python generate_report.py --model gemini-3.5-flash-lite    # modelo mais barato
```

Envia ao Gemini (por omissão `gemini-3.8-flash`) as reviews negativas e neutras, mais as estatísticas gerais do hotel. Grava `reports/<Nome do Hotel>_<AAAA-MM-DD>.md`. Se já existir um relatório desse hotel nesse dia, cria `_2`, `_3`, etc., sem apagar o anterior.

O relatório, em português de Portugal, tem estas secções:
1. resumo executivo;
2. tabela de problemas, com categoria, número de reviews, gravidade e IDs;
3. aspetos elogiados mesmo pelos hóspedes insatisfeitos;
4. evolução no tempo;
5. recomendações priorizadas por impacto e esforço;
6. limitações.

O modelo é instruído a basear-se apenas nas reviews e a citar os IDs em que se apoia, para se poder confirmar que não inventou nada. O `--dry-run` grava o prompt exato, que pode ir para anexo no relatório do projeto.

---

## Decisões e detalhes técnicos

- **Fuga de rótulo:** os títulos automáticos da Booking ("Exceptional", "Superb", "Disappointing"…) são gerados a partir da nota, por isso são **removidos** do texto. Se ficassem, o modelo aprendia a nota pelo título.
- **Desequilíbrio:** no dataset completo, cerca de 96% das reviews são positivas. O desequilíbrio é tratado de várias formas:
  - o treino é limitado por classe;
  - os modelos lineares usam `class_weight="balanced"`;
  - o Naive Bayes usa `sample_weight`;
  - o BERT usa cross-entropy ponderada.

  A métrica principal é a **macro-F1**.
- **Stopwords:** **não** são removidas, porque palavras como "not" e "no" mudam o sentimento. Os bigramas do TF-IDF captam expressões como "not clean".
- **Pré-processamento do TF-IDF:**
  - minúsculas e remoção de acentos e URLs;
  - `n't` → ` not`;
  - números → `0`;
  - letras repetidas reduzidas ("sooo" → "soo").
- **Escolha de hiperparâmetros:** sempre pela **validação**. O teste é usado uma única vez, no fim.
- **Memória:** com cerca de 1,85 milhões de reviews, o TF-IDF é ajustado uma vez por script, sem processos paralelos, e a validação e o teste ficam limitados a 100 000 reviews cada.

---

## Limitações

- **Só inglês:** os modelos foram treinados com reviews em inglês. Com texto em português **não dão erro, mas as previsões não servem** (quase tudo sai "positivo"). Para outras línguas:
  - traduzir antes para inglês; ou
  - treinar um modelo multilingue (`train_bert.py --model xlm-roberta-base`).
- **Classe neutra:** é a mais difícil para todos os modelos. Na Booking, uma nota 7–8 conta como "positiva", mas o texto costuma ser misto. Grande parte dos erros vem desta fronteira entre classes e não dos modelos.
- **Poucas negativas:** o dataset da Booking quase não tem notas baixas, e a maior parte das negativas vem do TripAdvisor.
- **TripAdvisor pré-processado:** este dataset já vem em minúsculas e sem stopwords. Afeta mais o transformer do que o TF-IDF.
- **Scraper:** depende da estrutura interna da Booking.com e pode deixar de funcionar se o site mudar. A Booking só mostra cerca dos últimos 3 anos de reviews. Usa-o com moderação, só para fins académicos e respeitando os termos de utilização do site.
- **Relatório:** é gerado automaticamente por um LLM a partir de uma classificação automática. Deve ser revisto por uma pessoa antes de ser usado para decisões.

---

## Problemas frequentes

| Erro | Solução |
|---|---|
| `Executable doesn't exist ... Chromium` | Falta o browser do Playwright: `python -m playwright install chromium` |
| `Não consegui abrir o painel de reviews` | Corre sem `--headless` e resolve na janela a verificação "não sou um robô", se aparecer |
| `Unable to find a usable engine; tried using: 'pyarrow'` | `python -m pip install pyarrow` |
| `WinError 1450` / falta de memória no treino | Reduz o treino: `--max-per-class 30000` |
| `Falta a chave da API` | Confirma que o `.env` está na raiz do projeto e tem `GEMINI_API_KEY=...` |
| `A chave ... não é válida` | Copia a chave completa de <https://aistudio.google.com/apikey> (começa por `AIza`) |
| `Não encontrei ... split.csv` / resultados não comparáveis | Corre primeiro um `train_*.py` local para criar o split e envia `data/splits/` para o Colab |
| `O dataset processado já foi criado` | Não é um erro. Para recriar: `python data_processing.py --force` |