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

Nesta branch, `camera_main.py` usa **Huateng/MVSDK por padrão**, sem ROS. Escolha
uma ou duas câmeras com `--camera-count 1` ou `--camera-count 2`.

Instale o SDK do fabricante para o seu sistema/arquitetura e coloque o arquivo
`mvsdk.py` na raiz do projeto, ou indique sua pasta com `--sdk-dir`. Esses arquivos
não são instalados pelo `requirements.txt` e não são distribuídos no repositório.

Listar câmeras e números de série, sem carregar o SegFormer:

```bash
python camera_main.py --list-cameras
```

Uma câmera (o JSON abaixo é um ponto de partida; ajuste a ROI ao enquadramento real):

```bash
python camera_main.py --camera-count 1 --camera-index 0 --config config/test_video_params.json --target center --camera-width 848 --camera-height 478 --camera-fps 30 --display-delay 1
```

Duas câmeras, com os JSONs de calibração de cada enquadramento e os seriais
retornados por `--list-cameras`:

```bash
python camera_main.py --camera-count 2 --camera-serial SERIAL_MESTRE --slave-serial SERIAL_ESCRAVA --config config/camera_master.json --slave-config config/camera_slave.json --camera-sync master_strobe --exposure-us 20000 --camera-fps 30
```

`camera_master.json` e `camera_slave.json` devem ser criados/calibrados por você;
não são calibrações prontas fornecidas pelo projeto. A ligação STROBE → TRIGGER
e o modo sem fio de sincronismo (`dual_soft_trigger`) estão explicados no guia.

As duas imagens passam pelo LKAS com ROI, histórico, controlador e exportações
independentes, compartilhando uma única instância do modelo. São duas estimativas
separadas; esta integração não faz fusão estéreo nem combina os dois comandos.

Para continuar usando webcam comum, selecione `--camera-backend opencv`:

```bash
python camera_main.py --camera-backend opencv --camera-index 0 --config config/test_video_params.json --camera-width 848 --camera-height 478
```

**Instalação Windows/Linux, conexões, calibração e exemplos completos:**
[Guia de câmeras Huateng](docs/huateng_cameras.md).

Os comandos de vídeo gravado via `main.py` continuam disponíveis e não exigem o SDK.

