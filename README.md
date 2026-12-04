## Descrição

Lane Keeping Assist usando SegFormer-B0

## Arquivos de testes

- `data/raw/test_video.mp4`
- `data/raw/video_02.mp4`
- `config/test_video_params.json`
- `config/video_02_params.json`
- `experiments/segformer_b0_final/best.pt`

## Ambiente

Use Python 3.11. Na primeira vez, crie o ambiente virtual e instale as dependencias:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nas proximas vezes, para ligar/ativar o ambiente virtual, execute:

```powershell
.\.venv\Scripts\Activate.ps1
```

Se o `requirements.txt` for alterado ou se precisar reinstalar as dependências, execute com o ambiente virtual ativo:

```powershell
pip install -r requirements.txt
```

## Executar video_01 / test_video

```powershell
python main.py --video video_01
```

## Executar video_02

```powershell
python main.py --video video_02
```

## Cores

Faixas de parametro:
- azul: faixa esquerda real
- vermelho: faixa direita real
- branco: centro das faixas
  
Faixas de controle:
- ciano: pseudo-lane 20 px a direita da faixa esquerda
- magenta: pseudo-lane 20 px a esquerda da faixa direita

## Exemplo comando

python main.py --video video_02  --pseudo-left-offset 20  --pseudo-right-offset 30 --target left

python main.py --video-path data/raw/video_04.mp4 --config config/test_video_params.json --target center --roi-top-left 0 220 --roi-top-right 848 220 --roi-bottom-left 0 360 --roi-bottom-right 848 360 --display-delay 1

## Câmera em tempo real

python camera_main.py --camera-index 0 --config config/test_video_params.json --target center --camera-width 848 --camera-height 478 --camera-fps 30 --roi-top-left 0 220 --roi-top-right 848 220 --roi-bottom-left 0 360 --roi-bottom-right 848 360 --display-delay 1


## Erro lateral em metros (somente visao, sem controle)

O `main.py` e o `camera_main.py` executam somente a pipeline de visao.
As linhas virtuais `left`, `center` e `right` e seus offsets em pixels continuam funcionando.
Nao sao gerados nem enviados comandos fisicos de direcao.

A pista possui **1,0 metro** de largura real (configuravel por `--lane-width-m`).
O erro e calculado na base da imagem BEV:

```text
erro_m = erro_px * largura_real_m / (right.x_base - left.x_base)
```

O sinal original e mantido: erro positivo significa que o centro do veiculo esta
a direita da referencia selecionada. A imagem assume que o centro horizontal da BEV
representa o ponto de referencia do veiculo; essa associacao deve ser verificada
com a camera instalada. A conversao e uma aproximacao baseada na largura visivel
e exige validacao geometrica antes de ser tratada como medida de precisao.

Se uma das bordas estiver indisponivel (ou a largura detectada for invalida),
`error_m` recebe `None` e aparece como `--` na tela, sem inventar uma
medida. Com `--print-error-m`, a saida textual e `ERROR_M=nan` nesses frames.
Em frames validos, a saida textual tem o formato `ERROR_M=+0.125000`.
Nao ha comunicacao com o controlador externo nesta etapa.

### Exemplo com video

```bash
python main.py --video video_01 --target center --lane-width-m 1.0 --print-error-m --export-dataset experiments/erro_metros.csv
```

### Exemplo com uma camera OpenCV

```bash
python camera_main.py --camera-index 0 --config config/test_video_params.json --target left --pseudo-left-offset 20 --lane-width-m 1.0 --print-error-m
```

O CSV inclui `error_m` e preserva `error_px` apenas para diagnostico.
Os modulos `controller.py` e `pipeline_control.py` permanecem inalterados.


## Interface de operacao (menu inicial)

Ao executar `main.py` ou `camera_main.py`, a imagem da fonte indicada na linha
de comando aparece primeiro, com os botoes **Treinar modelo**, **Testes / Rodar
visao** e **Fechar**. Para video, o menu mostra o primeiro frame e o modo
selecionado reabre o video do inicio. Para camera, o menu mostra a imagem ao vivo;
a fonte e reaberta ao mudar de etapa. Apenas uma fonte e aberta de cada vez.

### Testes / Rodar visao

O painel exibe a imagem original com ROI, a segmentacao BEV com as referencias
virtuais, o FPS real de processamento e o FPS informado pela fonte. A tabela
apresenta a posicao X da referencia selecionada, o centro estimado do veiculo
e a diferenca entre eles, tanto em pixels BEV quanto em metros.

A origem das posicoes em metros e a borda esquerda real da pista:
`x_m = (x_px - left.x_base) * lane_width_m / (right.x_base - left.x_base)`.
O centro do veiculo continua sendo a metade da largura da BEV; a posicao
fisica precisa ser validada na camera instalada. As medidas sao aproximadas
ate a calibracao geometrica ser verificada.

Use os botoes Esquerda, Central ou Direita para trocar a referencia durante
o teste. A troca fica registrada na linha CSV correspondente ao proximo
frame processado. Espaco ou Pausar permite pausar. O botao Fechar e salvar CSV
(e tambem Q, ESC, X da janela ou fim do video) encerra o teste e fecha o CSV.

Sem informar `--export-dataset`, cada sessao grava automaticamente um arquivo
novo em `experiments/vision_logs/visao_<data>_<hora>_<id>.csv`. Os registros sao
gravados e descarregados do buffer a cada frame, nao apenas no encerramento.
Para escolher um arquivo especifico, use `--export-dataset caminho.csv`
(atencao: esse caminho explicito e sobrescrito em nova execucao).

Colunas principais: `frame`, `timestamp_s`, `target`, `target_x`,
`vehicle_center_x`, `target_x_m`, `vehicle_center_x_m`, `error_px`,
`error_m`, `lane_width_px`, `lane_width_m`, `actual_fps`,
`metric_available`, `metric_fresh`. Posicoes em metros indisponiveis
sao deixadas em branco. `metric_fresh=0` indica ausencia de medida valida
ou uso de historico, e nao deve ser confundido com uma nova deteccao.

```bash
python main.py --video video_01 --target center
python camera_main.py --camera-index 0 --config config/test_video_params.json --target center
```

Para pular o menu inicial, use `--mode vision` ou `--mode train`.

### Treinar modelo

O menu de treinamento tem tres etapas:

1. Coletar/anotar imagens de treino.
2. Coletar/anotar imagens de validacao.
3. Treinar o modelo (ajuste fino do checkpoint indicado por `--checkpoint`).

Em cada frame de anotacao, clique em pontos consecutivos ao longo de uma
faixa real de cada vez, selecionando Esquerda ou Direita. Marque o centro
do traco pintado, com pontos suficientes para representar as curvas.
Nao anote as pseudo-lanes. Salvar e avancar exige no minimo dois pontos
por lado; use Pular frame se as duas faixas nao estiverem visiveis.
A espessura da mascara e configuravel em pixels BEV com
`--train-mask-width` (padrao 7); ajuste-a de acordo com a largura
visivel das marcas. `--train-stride` (padrao 30) define o intervalo
de frames coletados. Concluir anotacao volta ao menu de treinamento.

As imagens BEV com CLAHE e mascaras binarias sao armazenadas em:

```text
data/training_lanes/
  train/images/
  train/masks/
  val/images/
  val/masks/
```

Use videos/percursos distintos para treino e validacao: execute o programa
com o video de treino, anote no conjunto treino, feche, execute com outro
video e anote no conjunto validacao. Ambos usam a mesma pasta de dados.
Nao misture frames quase identicos nos dois conjuntos: a separacao e feita
pelo operador, nao automaticamente por arquivo de origem.
Para usar outra pasta, informe `--train-data`.

O treinamento utiliza o checkpoint existente, com AdamW e entropia cruzada
ponderada, e valida por IoU da classe faixa a cada epoca. O melhor checkpoint
de validacao e salvo separadamente em
`experiments/segformer_finetune_<data>_<hora>_<id>/best.pt`.
Nenhum download de pesos e necessario. Os checkpoints originais
sao preservados. Treinamento interrompido conserva o melhor checkpoint
das epocas completas, caso exista.

Parametros: `--train-epochs 10`, `--train-batch 2`, `--train-lr 0.00003`,
`--eval-width 384`, `--eval-height 256` (ajuste tamanho e batch conforme a RAM/GPU).
Para testar o novo modelo, reinicie o programa passando o caminho impresso
ao final do treinamento em `--checkpoint`.

A interface usa OpenCV HighGUI e exige uma sessao grafica funcional.
O treinamento e o teste de visao sao separados; nao ha controle de direcao.
A camera ao vivo utiliza o backend OpenCV existente (nao implementa SDK
proprietario nesta etapa). A compatibilidade e o desempenho na Jetson
devem ser verificados no equipamento.
