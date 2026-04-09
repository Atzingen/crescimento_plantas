# Crescimento de Plantas - Analise por Segmentacao de Imagens

Comparacao de dois metodos de segmentacao para medir o crescimento de alface ao longo do tempo a partir de imagens timelapse:

1. **Filtro HSV** - segmentacao por faixa de cor no espaco HSV
2. **SAM3** (Segment Anything Model 3) - segmentacao semantica via text prompt "lettuce"

Adicionalmente, os parametros do filtro HSV sao otimizados usando o SAM3 como ground truth, resultando em um filtro HSV calibrado com correlacao de 0.999 e IoU medio de 0.85 com o SAM3.

## Estrutura

```
analise_crescimento.py    # Compara HSV original vs SAM3 (graficos + mascaras)
otimizar_hsv.py           # Otimiza parametros HSV usando SAM3 como ground truth
gerar_video.py            # Video timelapse: original + HSV + SAM3 + grafico
gerar_video_otimizado.py  # Video timelapse: HSV otimizado vs SAM3 + IoU + diff
requirements.txt
```

## Preparacao dos dados

As imagens nao estao incluidas no repositorio. Para rodar o projeto:

1. Crie uma pasta `Crescimento_1/` na raiz do projeto
2. Coloque as imagens `.jpg` dentro dela
3. As imagens devem seguir o padrao de nome: `AAAA-MM-DD_HH-MM-SS.jpg` (ex: `2026-02-26_10-56-10.jpg`)

As imagens sao fotos de alface em ambiente controlado, tiradas a cada ~15 minutos.

## Modelo SAM3

O checkpoint `sam3.pt` (~3.4 GB) precisa ser baixado manualmente do HuggingFace (modelo com acesso restrito):

```bash
# Requer login no HuggingFace com acesso aprovado ao modelo facebook/sam3
pip install huggingface_hub
huggingface-cli login
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='facebook/sam3', filename='sam3.pt', local_dir='.')"
```

Acesse https://huggingface.co/facebook/sam3 para solicitar acesso.

## Instalacao

```bash
pip install -r requirements.txt
```

Requer GPU NVIDIA com CUDA para o SAM3. Testado com RTX 4090, CUDA 12.8, Python 3.13.

## Uso

### 1. Analise HSV vs SAM3

```bash
python analise_crescimento.py
```

Gera:
- `crescimento_alface.png` - grafico temporal de pixels (media movel, diurno, diferenca relativa)
- `mascaras_comparacao.png` - mascaras lado a lado em 3 momentos (inicio, meio, fim)

### 2. Otimizacao dos parametros HSV

```bash
python otimizar_hsv.py
```

Usa Differential Evolution (scipy) para encontrar os parametros HSV que maximizam o IoU com as mascaras do SAM3. Gera:
- `hsv_otimizado.png` - comparacao HSV original vs otimizado vs SAM3
- `mascaras_otimizado.png` - mascaras dos 3 metodos lado a lado

### 3. Videos timelapse

```bash
python gerar_video.py                # HSV original vs SAM3 (todas as 672 imagens)
python gerar_video_otimizado.py      # HSV otimizado vs SAM3 com diff e IoU
```

## Resultados

### Parametros HSV

| | H min | H max | S min | S max | V min | V max |
|---|---|---|---|---|---|---|
| Original | 20 | 85 | 30 | 255 | 60 | 255 |
| Otimizado | 31 | 82 | 71 | 254 | 98 | 254 |

### Metricas

| | IoU medio com SAM3 | Correlacao com SAM3 |
|---|---|---|
| HSV original | 0.545 | 0.935 |
| HSV otimizado | 0.855 | 0.999 |
