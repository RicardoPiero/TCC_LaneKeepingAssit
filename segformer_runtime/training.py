"""Coleta supervisionada de faixas e ajuste fino local do SegFormer-B0."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .interface import Window, blank, show_image, text, INK, MUTED, ACCENT
from .model import load_checkpoint


def save_pair(root, split, image, mask):
    if split not in ("train", "val"):
        raise ValueError("Split invalido")
    root = Path(root) / split
    images, masks = root / "images", root / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex + ".png"
    image_path, mask_path = images / name, masks / name
    try:
        if not cv2.imwrite(str(image_path), image) or not cv2.imwrite(str(mask_path), mask):
            raise OSError("Nao foi possivel salvar a imagem/mascara")
    except Exception:
        for path in (image_path, mask_path):
            if path.exists():
                path.unlink()
        raise
    return name


def paired_paths(root, split):
    folder = Path(root) / split
    images = {p.name: p for p in (folder / "images").glob("*.png")}
    masks = {p.name: p for p in (folder / "masks").glob("*.png")}
    if images.keys() != masks.keys():
        raise ValueError("Imagens e mascaras sem pares em " + str(folder))
    return [(images[name], masks[name]) for name in sorted(images)]


def lane_mask(shape, points, thickness):
    """Mascara binaria: classe 1 nos tracos reais, 0 no restante."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    for side in ("left", "right"):
        if len(points[side]) >= 2:
            cv2.polylines(mask, [np.asarray(points[side], dtype=np.int32)],
                          False, 255, thickness, cv2.LINE_8)
    return mask


def capture_annotations(args, source, config, split):
    from . import pipeline as base

    if args.train_stride < 1 or args.train_mask_width < 1:
        raise ValueError("Stride e espessura devem ser positivos")
    cfg = base.apply_roi_overrides(base.load_runtime_config(config), args)
    cap = cv2.VideoCapture(source)
    win = None
    saved = 0
    try:
        if not cap.isOpened():
            raise RuntimeError("Nao foi possivel abrir: " + str(source))
        win = Window("LKA - Anotacao")
        first = True
        while True:
            for _ in range(1 if first else args.train_stride):
                ok, raw = cap.read()
                if not ok:
                    return saved
            first = False
            base.validate_roi(cfg, raw.shape[1], raw.shape[0])
            image = base.apply_clahe(base.apply_bev(raw, cfg), cfg)
            points = {"left": [], "right": []}
            side = "left"
            while True:
                canvas = blank()
                text(canvas, "ANOTACAO SUPERVISIONADA | " + split.upper(), 24, 40, 0.8, INK, 2)
                text(canvas, "Marque as faixas REAIS (nao as linhas virtuais). Clique em pontos ao longo de cada faixa.", 24, 73, 0.57, MUTED)
                preview = image.copy()
                for name, color in (("left", (255, 150, 0)), ("right", (0, 140, 255))):
                    pts = points[name]
                    if len(pts) >= 2:
                        cv2.polylines(preview, [np.asarray(pts, dtype=np.int32)], False, color,
                                      args.train_mask_width, cv2.LINE_AA)
                    for px, py in pts:
                        cv2.circle(preview, (px, py), 4, color, -1)
                ix, iy, iw, ih = show_image(canvas, preview, (24, 95, 866, 765))
                text(canvas, "Amostras salvas: " + str(saved), 900, 118, 0.6)
                text(canvas, "Esquerda: " + str(len(points["left"])) + " pontos", 900, 155, 0.57)
                text(canvas, "Direita: " + str(len(points["right"])) + " pontos", 900, 185, 0.57)
                win.add(canvas, "left", (900, 205, 1252, 255), "Anotar esquerda", side == "left")
                win.add(canvas, "right", (900, 270, 1252, 320), "Anotar direita", side == "right")
                win.add(canvas, "undo", (900, 335, 1252, 385), "Desfazer ponto")
                win.add(canvas, "clear", (900, 400, 1252, 450), "Limpar anotacao")
                win.add(canvas, "save", (900, 465, 1252, 525), "Salvar e avancar", True)
                win.add(canvas, "skip", (900, 540, 1252, 590), "Pular frame")
                win.add(canvas, "close", (900, 605, 1252, 665), "Concluir anotacao")
                text(canvas, "Minimo: 2 pontos por faixa", 900, 710, 0.52, MUTED)
                text(canvas, "Q / ESC: concluir", 900, 738, 0.52, MUTED)
                action, _ = win.poll(canvas, 20)
                if action == "close":
                    return saved
                if action in ("left", "right"):
                    side = action
                elif action == "undo" and points[side]:
                    points[side].pop()
                elif action == "clear":
                    points = {"left": [], "right": []}
                elif action == "skip":
                    break
                elif action == "save" and all(len(p) >= 2 for p in points.values()):
                    mask = lane_mask(image.shape, points, args.train_mask_width)
                    save_pair(args.train_data, split, image, mask)
                    saved += 1
                    break
                if win.image_click is not None:
                    x, y = win.image_click
                    win.image_click = None
                    if ix <= x < ix+iw and iy <= y < iy+ih:
                        px = min(image.shape[1]-1, int((x-ix)*image.shape[1]/iw))
                        py = min(image.shape[0]-1, int((y-iy)*image.shape[0]/ih))
                        points[side].append((px, py))
    finally:
        cap.release()
        if win is not None:
            win.close()


class LaneDataset(Dataset):
    def __init__(self, pairs, size, mean, std):
        self.pairs = pairs
        self.size = size
        self.mean = torch.as_tensor(mean, dtype=torch.float32).reshape(3, 1, 1)
        self.std = torch.as_tensor(std, dtype=torch.float32).reshape(3, 1, 1)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        image_path, mask_path = self.pairs[i]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or image.shape[:2] != mask.shape:
            raise ValueError("Par imagem/mascara invalido: " + str(image_path))
        image = cv2.resize(image, self.size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        return (tensor-self.mean)/self.std, torch.from_numpy((mask > 0).astype(np.int64))


class TrainingCancelled(Exception):
    pass


def progress(win, lines):
    canvas = blank()
    text(canvas, "TREINAMENTO | SegFormer-B0", 40, 60, 0.95, INK, 2)
    for i, line in enumerate(lines):
        text(canvas, line, 40, 155+50*i, 0.68, ACCENT if i==0 else INK)
    win.add(canvas, "close", (900, 700, 1240, 765), "Interromper treinamento")
    action, _ = win.poll(canvas, 1)
    if action == "close":
        raise TrainingCancelled()


def fine_tune(args, train_pairs, val_pairs, win):
    if not train_pairs or not val_pairs:
        raise ValueError("Anote amostras de treino e validacao antes de treinar")
    if args.train_epochs < 1 or args.train_batch < 1 or not np.isfinite(args.train_lr) or args.train_lr <= 0:
        raise ValueError("Parametros de treinamento invalidos")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    progress(win, ["Carregando checkpoint...", "Dispositivo: " + str(device)])
    model, mean, std = load_checkpoint(args.checkpoint, device)
    if int(model.config.num_labels) != 2:
        raise ValueError("O treinamento requer um checkpoint binario (fundo/faixa)")
    size = (args.eval_width, args.eval_height)
    train_ds = LaneDataset(train_pairs, size, mean, std)
    val_ds = LaneDataset(val_pairs, size, mean, std)
    train_loader = DataLoader(train_ds, batch_size=args.train_batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.train_batch, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.train_lr)
    weights = torch.tensor([1.0, 4.0], device=device)
    output = Path("experiments") / ("segformer_finetune_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    best = -1.0
    best_path = output / "best.pt"

    for epoch in range(1, args.train_epochs+1):
        model.train()
        running = 0.0
        for step, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(pixel_values=images).logits
            logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(logits, labels, weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Loss nao finita durante treinamento")
            loss.backward()
            optimizer.step()
            running += float(loss.detach().item())
            progress(win, [f"Epoca {epoch}/{args.train_epochs} | Treino {step}/{len(train_loader)}",
                           f"Loss treino: {running/step:.5f}", "Dispositivo: " + str(device),
                           f"Melhor IoU validacao: {max(0.0, best):.4f}"])
        model.eval()
        intersection = union = 0
        val_loss = 0.0
        with torch.no_grad():
            for step, (images, labels) in enumerate(val_loader, 1):
                images, labels = images.to(device), labels.to(device)
                logits = F.interpolate(model(pixel_values=images).logits,
                                       size=labels.shape[-2:], mode="bilinear", align_corners=False)
                val_loss += float(F.cross_entropy(logits, labels, weight=weights).item())
                prediction = logits.argmax(dim=1) == 1
                truth = labels == 1
                intersection += int((prediction & truth).sum().item())
                union += int((prediction | truth).sum().item())
                progress(win, [f"Epoca {epoch}/{args.train_epochs} | Validacao {step}/{len(val_loader)}",
                               f"Loss validacao: {val_loss/step:.5f}"])
        iou = intersection / max(1, union)
        print(f"Epoca {epoch}: train_loss={running/len(train_loader):.5f} val_loss={val_loss/len(val_loader):.5f} val_iou={iou:.5f}", flush=True)
        if iou > best:
            best = iou
            temp = output / "best.tmp"
            torch.save({"config": model.config.to_dict(),
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "image_mean": torch.as_tensor(mean).tolist(),
                        "image_std": torch.as_tensor(std).tolist()}, temp)
            temp.replace(best_path)
    return best_path


def training_menu(args, source, config):
    message = "Anote imagens e mascaras antes de iniciar o treinamento."
    win = Window("LKA - Treinamento")
    try:
        while True:
            try:
                train_pairs = paired_paths(args.train_data, "train")
                val_pairs = paired_paths(args.train_data, "val")
                counts = f"Treino: {len(train_pairs)} imagens | Validacao: {len(val_pairs)} imagens"
            except ValueError as exc:
                train_pairs, val_pairs = [], []
                counts = str(exc)
            canvas = blank()
            text(canvas, "PREPARACAO E TREINAMENTO", 36, 50, 0.9, INK, 2)
            text(canvas, counts, 36, 110, 0.72, ACCENT)
            text(canvas, "Use gravacoes distintas para treino e validacao.", 36, 155, 0.63, MUTED)
            text(canvas, "O modelo aprende a segmentar as duas faixas reais; as referencias virtuais continuam geometricas.", 36, 192, 0.55, MUTED)
            win.add(canvas, "annotate_train", (36, 230, 620, 325), "1. Coletar / anotar treino")
            win.add(canvas, "annotate_val", (660, 230, 1244, 325), "2. Coletar / anotar validacao")
            win.add(canvas, "fit", (36, 355, 1244, 450), "3. Treinar modelo (ajuste fino)", True)
            text(canvas, f"Epocas: {args.train_epochs} | Batch: {args.train_batch} | LR: {args.train_lr:g}", 36, 495, 0.64)
            text(canvas, message[:130], 36, 565, 0.53, MUTED)
            win.add(canvas, "close", (900, 695, 1244, 765), "Fechar")
            action, _ = win.poll(canvas, 30)
            if action == "close":
                return
            if action in ("annotate_train", "annotate_val"):
                win.close()
                try:
                    count = capture_annotations(args, source, config, "train" if action == "annotate_train" else "val")
                    message = f"Anotacao concluida: {count} novos pares salvos."
                except Exception as exc:
                    message = "Falha: " + str(exc)
                    print(message, flush=True)
                win = Window("LKA - Treinamento")
            elif action == "fit":
                if not train_pairs or not val_pairs:
                    message = "Anote dados nos dois conjuntos antes de treinar."
                    continue
                win.close()
                train_win = Window("LKA - Ajuste fino")
                try:
                    output = fine_tune(args, train_pairs, val_pairs, train_win)
                    message = "Modelo salvo: " + str(output)
                    print(message, flush=True)
                except TrainingCancelled:
                    message = "Treinamento interrompido; checkpoints de epocas concluidas foram preservados."
                except Exception as exc:
                    message = "Falha no treinamento: " + str(exc)
                    print(message, flush=True)
                finally:
                    train_win.close()
                win = Window("LKA - Treinamento")
    finally:
        win.close()
