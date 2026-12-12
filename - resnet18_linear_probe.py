"""Train only a linear classification head on frozen ImageNet ResNet18 features."""
import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
CLASSES = ['cotton', 'palmer']


def square(image):
    w, h = image.size
    side = max(w, h)
    return transforms.functional.pad(image, [(side-w)//2, (side-h)//2, side-w-(side-w)//2, side-h-(side-h)//2], fill=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'processed_dataset')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0003)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be at least 1')
    for split in ['train', 'valid', 'test']:
        for cls in CLASSES:
            if not (args.data / split / cls).is_dir():
                parser.error(f'Missing dataset directory: {args.data / split / cls}')

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print('Device:', device)

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    common = [transforms.Lambda(square), transforms.Resize((224, 224))]
    train_transform = transforms.Compose(common + [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(20), transforms.ToTensor(), normalize])
    eval_transform = transforms.Compose(common + [transforms.ToTensor(), normalize])
    data = {s: datasets.ImageFolder(args.data / s, transform=train_transform if s == 'train' else eval_transform) for s in ['train', 'valid', 'test']}
    for s, ds in data.items():
        if ds.classes != CLASSES:
            raise ValueError(f'{s}: expected {CLASSES}, found {ds.classes}')
        print(s, len(ds), dict(zip(CLASSES, np.bincount(ds.targets, minlength=2))))
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=s == 'train', num_workers=0) for s, ds in data.items()}

    # Freeze the ImageNet backbone BEFORE replacing the classifier.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=args.lr)
    print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))
    print('Frozen parameters:', sum(p.numel() for p in model.parameters() if not p.requires_grad))

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        ys, preds = [], []
        loss_sum = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item() * len(y)
            ys.extend(y.cpu().tolist())
            preds.extend(logits.argmax(1).cpu().tolist())
        return loss_sum / len(ys), np.array(ys), np.array(preds)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        # Keep BatchNorm running statistics frozen as well as weights.
        model.eval()
        model.fc.train()
        running_loss = correct = total = 0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        val_loss, y, pred = evaluate(loaders['valid'])
        score = f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)
        print(f'Epoch {epoch:02d}/{args.epochs} | train loss {running_loss/total:.4f} | train acc {correct/total:.4f} | val loss {val_loss:.4f} | val acc {(y==pred).mean():.4f} | val macro F1 {score:.4f}', flush=True)
        if score > best_f1:
            best_f1, best_epoch = score, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state)
    output = ROOT / 'resnet18_linear_probe_best.pth'
    torch.save({'model_state_dict': best_state, 'classes': CLASSES, 'epoch': best_epoch, 'val_macro_f1': best_f1, 'method': 'linear_probe', 'backbone_weights': 'ImageNet'}, output)
    print(f'Best epoch: {best_epoch}; saved to {output}')
    _, y, pred = evaluate(loaders['test'])
    print(f'\nTest accuracy: {(y == pred).mean():.4f}')
    print(classification_report(y, pred, labels=[0, 1], target_names=CLASSES, digits=4, zero_division=0))
    print('Confusion matrix (rows=true, columns=predicted):\n', confusion_matrix(y, pred, labels=[0, 1]))


if __name__ == '__main__':
    main()
