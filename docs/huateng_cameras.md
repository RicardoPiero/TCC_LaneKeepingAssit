# Câmeras Huateng no LKAS

`camera_main.py` adquire imagens pelo SDK Huateng/MVSDK e as entrega ao mesmo
processamento SegFormer-B0, BEV, rastreamento temporal e controlador usado nos
vídeos. O padrão é uma câmera Huateng. A opção `--camera-count 2` habilita duas.
Não é necessário ROS nem compilar a aplicação em C++.

## Dependências

Use o ambiente Python 3.11 descrito no README e instale `requirements.txt`.
Além disso, são necessários dois componentes externos:

1. SDK nativo correspondente à câmera, ao sistema operacional e à arquitetura.
2. Interface Python `mvsdk.py` fornecida nos exemplos do SDK, de preferência da
   mesma versão do SDK instalado.

Não basta `pip install opencv-python`. O projeto não distribui o SDK e não
presume que um pacote chamado `mvsdk` encontrado no pip seja o wrapper correto.
Copie `mvsdk.py` para a raiz do repositório, junto de `camera_main.py`, ou use:

```bash
python camera_main.py --sdk-dir /caminho/para/pasta_do_mvsdk --list-cameras
```

No Windows, o mesmo argumento aceita caminhos Windows, entre aspas se houver
espaços. Instale o SDK Windows do fornecedor e verifique se `MVCAMSDK_X64.dll`
(Python 64 bits) ou `MVCAMSDK.dll` (Python 32 bits), junto de suas dependências,
pode ser localizado pelo carregador do SDK. Reinicie o terminal/IDE depois da
instalação, se o instalador alterar o PATH.

No Linux, descompacte o SDK e, na pasta que contém `install.sh`, siga o
instalador do fornecedor. O fluxo indicado no projeto de referência é:

```bash
chmod +x install.sh
sudo ./install.sh
sudo ldconfig
```

O wrapper carrega `libMVSDK.so`. Em PC Intel/AMD de 64 bits, use x64; em Jetson com
sistema ARM64, use ARM64. Confira com `uname -m`. Siga as instruções de permissões
USB do pacote. Se o nó ROS já funciona na máquina, o SDK instalado pode ser
reutilizado; não é necessário reinstalá-lo apenas para usar Python.

Fontes para obter os componentes:

- [Huateng: Software Download](https://huatengvision.com/download/1/): SDK e
  `Python_Example`. O acesso direto falhou durante a consulta de 26/09/2026.
- [MindVision: Software Download](https://www.mindvision.ltd/Service-Support/Software-Download.html):
  lista SDK Linux e `Industrial Camera Python Programming Development Kit V2.0 -
  For Windows & Linux.zip`, em **DEMO Development Routine**. O download consultado
  exigiu login. É uma alternativa da mesma família de API; a compatibilidade da
  versão com a câmera Huateng específica precisa ser confirmada no equipamento.

Feche o visualizador do fabricante, o nó ROS e outros programas que estejam
usando a mesma câmera antes de iniciar o LKAS.

## Identificar as câmeras

```bash
python camera_main.py --list-cameras
```

O comando mostra índice, nome e serial sem carregar o SegFormer. Prefira
`--camera-serial` (mestre/única) e `--slave-serial` à seleção por índice, porque a
ordem USB pode mudar a cada conexão. Os seriais do repositório de referência
pertencem às câmeras do autor; não são usados como padrão aqui.

## Uma câmera

```bash
python camera_main.py --camera-count 1 --camera-serial SEU_SERIAL --config config/test_video_params.json --camera-width 848 --camera-height 478 --target center
```

O exemplo usa o JSON já existente como ponto de partida, não como calibração
comprovada da câmera real. Ajuste ROI/BEV ao enquadramento.

Neste runtime, até a câmera única usa software trigger: cada iteração solicita
uma imagem nova, recebe e libera seu buffer antes da próxima iteração. Assim,
uma pausa ou inferência demorada não acumula uma fila contínua de imagens antigas.

Para exposição manual de 20 ms, acrescente `--exposure-us 20000`. Sem exposição
ou ganho manual, a autoexposição fica ligada. `--gain` é um inteiro raw do SDK,
não dB, e também desliga a autoexposição.

## Duas câmeras

Cada câmera tem seu próprio:

- JSON de ROI/BEV/CLAHE;
- histórico de detecção e rastreamento;
- controlador e resultado de direção;
- janela e arquivo de exportação.

O modelo SegFormer e seus pesos são carregados uma única vez. As duas inferências
são executadas sequencialmente, usando essa mesma instância. A taxa efetiva
depende do computador, do modelo, da exposição e da gravação em disco.

Não há concatenação das imagens antes da detecção, calibração estéreo, cálculo
de profundidade ou fusão dos comandos. Os dois resultados permanecem separados.

### Preparar os JSONs

Copie um JSON existente para `config/camera_master.json` e outro para
`config/camera_slave.json`, ajustando ROI, BEV e CLAHE para cada câmera. Na ROI,
os pontos são medidos na imagem entregue ao LKAS, depois de eventual
redimensionamento por `--camera-width/--camera-height`.

O programa exige `--slave-config` quando há duas câmeras. As opções de linha de
comando `--roi-top-left`, `--roi-top-right`, `--roi-bottom-left` e
`--roi-bottom-right` afetam somente a mestre. A escrava usa os pontos do seu JSON.
Por padrão, ambas usam o mesmo `--target`; use `--slave-target` para escolher
outro alvo na escrava. Os parâmetros do controlador são os mesmos, mas os
estados internos são independentes.

### Ligação do README de referência: master_strobe

A ligação abaixo é a descrita para HT-SUA134GC-T com conector na variante
**`-T1V-C`**. Confirme essa variante: outros conectores têm pinagens diferentes.

| Mestre | Escrava |
| --- | --- |
| Pino 4, verde: STRB_OUT+ | Pino 2, branco: TRIG_IN+ |
| Pino 5, amarelo: retorno comum | Pino 5, amarelo: retorno comum |

As duas câmeras permanecem conectadas por USB3 ao computador. Os fios GPIO
transportam o sincronismo, não a imagem. Na alimentação USB descrita pelo
README, os pinos 1/6 da alimentação externa não são usados.

```bash
python camera_main.py --camera-count 2 --camera-serial SERIAL_MESTRE --slave-serial SERIAL_ESCRAVA --config config/camera_master.json --slave-config config/camera_slave.json --camera-sync master_strobe --exposure-us 20000 --camera-fps 30
```

A mestre fica em software trigger, a escrava em hardware trigger, e a saída
STROBE da mestre acompanha a exposição. `--strobe-polarity 1` usa nível ativo alto
e borda de subida na escrava; `0` usa nível ativo baixo e borda de descida.
O programa espera GPO1 atribuído a STROBE e GPI1 atribuído a TRIGGER, como no
README. Se foram reconfigurados no utilitário do SDK, restaure essas funções.

O README original alerta que uma saída optoisolada que apenas drena corrente
pode precisar de um circuito de alimentação/pull-up para acionar a entrada da
outra câmera. A ligação direta não pode ser garantida pelo software. Verifique
níveis, corrente e circuito no manual do modelo antes de adicionar alimentação;
não aplique 12 V nos pinos de sinal por tentativa.

### Duas câmeras sem fios de sincronismo: dual_soft_trigger

```bash
python camera_main.py --camera-count 2 --camera-serial SERIAL_MESTRE --slave-serial SERIAL_ESCRAVA --config config/camera_master.json --slave-config config/camera_slave.json --camera-sync dual_soft_trigger
```

As duas continuam conectadas por USB3. O programa solicita o disparo de uma e
depois da outra, e recebe os dois buffers em threads separadas. As chamadas
sequenciais não garantem exposições simultâneas. Esse é o modo selecionado no
YAML do repositório de referência consultado, embora seu README também descreva
a fiação para `master_strobe`.

Só há um ciclo de disparo pendente por vez. Se uma das câmeras falhar ou atingir
`--timeout-ms` (padrão: 2000), o programa encerra a aquisição, libera ambas e
preserva os dados já exportados. Não reutiliza uma imagem anterior como se fosse
do novo par. Reinicie depois de corrigir a causa.

O modo de gerador externo comum (`external`) não está incluído nesta integração.
Os timestamps exportados são de recebimento no computador, não uma medição de
sincronismo entre sensores. Mesmo no STROBE, existe atraso da entrada da escrava.

## Resolução e exibição

Para Huateng, `--camera-width` e `--camera-height` **redimensionam a imagem inteira
em software antes do LKAS**, sem recortar o sensor. Assim, tamanhos como 848×478
não dependem das restrições de ROI do SDK. Informe os dois juntos. Se a proporção
mudar, a imagem será esticada: calibre os pontos de ROI nessa resolução final.
Sem esses argumentos, é usada a resolução carregada pelo SDK.

Câmeras mono são convertidas para três canais antes do pipeline, que espera BGR.
Os buffers NumPy têm memória própria; uma captura seguinte não altera a imagem
em processamento.

**Q/ESC** ou fechar uma janela encerra todas as câmeras. **Espaço** pausa/retoma
as duas. **Ctrl+C** também encerra. `--camera-fps` limita a frequência solicitada
de aquisição; não garante esse desempenho incluindo a inferência.

## Exportar e executar sem janela

```bash
python camera_main.py --camera-count 1 --config config/test_video_params.json --camera-width 848 --camera-height 478 --no-display --max-frames 100 --export-dataset experiments/camera.csv
```

Para duas câmeras, `--export-dataset experiments/camera.csv` cria
`camera_master.csv` e `camera_slave.csv`. O mesmo sufixo é aplicado aos arquivos
de `--output-video`. Em uma câmera, o nome solicitado é mantido. `--max-frames`
conta ciclos: em duas câmeras, 100 ciclos produzem 100 linhas por câmera.
`--no-display` é útil via SSH; omitir `--max-frames` mantém a captura até Ctrl+C
ou erro.

## Webcam e vídeo gravado

```bash
python camera_main.py --camera-backend opencv --camera-index 0 --config config/test_video_params.json --camera-width 848 --camera-height 478
python main.py --video video_01
```

A alternativa OpenCV aceita uma webcam. Os comandos de vídeo gravado não
importam nem exigem `mvsdk.py`. O projeto não altera globalmente `cv2.VideoCapture`
ou `Path` para interceptar a câmera.

## Diagnóstico e validação

| Erro | Verificação |
| --- | --- |
| Falta `mvsdk.py` | Coloque o arquivo do SDK na raiz ou use `--sdk-dir`. |
| Falta `.so`/`.dll` | Instalação nativa, arquitetura e dependências do SDK. |
| Nenhuma câmera | Cabo/porta USB3, permissões USB, driver e visualizador do fornecedor. |
| Câmera ocupada | Feche ROS, visualizadores e outros programas de aquisição. |
| ROI fora da imagem | Ajuste JSON e resolução final entregue ao LKAS. |
| Timeout apenas na escrava | Teste `dual_soft_trigger` e investigue fiação, polaridade e circuito de trigger. |

Testes que não exigem câmera física nem pesos do modelo:

```bash
python -m unittest discover -s tests -v
```

Os testes usam SDK e inferência simulados, com operações reais de OpenCV/NumPy
para pré-processamento, geometria, rastreamento, controlador e exportação. Eles
cobrem os modos de captura, falhas, memória, seleção por serial e independência
dos dois fluxos. Uma comparação adicional com o runtime anterior, em seis frames
sintéticos incluindo perda das faixas, preservou todos os campos de CSV exceto
os tempos de processamento e FPS medidos.

**A câmera física e a inferência com os pesos treinados não foram executadas no
ambiente de desenvolvimento desta alteração.** A instalação nativa, pinagem,
exposição, desempenho e calibração precisam ser validados no equipamento.

Referência da API e das conexões:
[danilo-alima/huateng_camera_node](https://github.com/danilo-alima/huateng_camera_node).
