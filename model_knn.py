"""KNN on raw pixels, trained ResNet18 features, or frozen DINOv2 features."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'processed_dataset'
CLASSES = ['cotton', 'palmer']


def square(image):
    w, h = image.size
    side = max(w, h)
    return transforms.functional.pad(image, [(side-w)//2, (side-h)//2, side-w-(side-w)//2, side-h-(side-h)//2], fill=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', choices=['pixels', 'resnet', 'dinov2'], default='pixels')
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    encoder = None
    steps = [transforms.Lambda(square), transforms.Resize((64, 64) if args.features == 'pixels' else (224, 224)), transforms.ToTensor()]
    if args.features != 'pixels':
        steps.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
        if args.features == 'resnet':
            checkpoint = torch.load(ROOT / 'resnet18_best.pth', map_location='cpu', weights_only=True)
            if checkpoint['classes'] != CLASSES:
                raise ValueError('Checkpoint class mismatch')
            encoder = models.resnet18(weights=None)
            encoder.fc = nn.Linear(encoder.fc.in_features, 2)
            encoder.load_state_dict(checkpoint['model_state_dict'])
            encoder.fc = nn.Identity()  # 512-dimensional embedding
        else:
            # First run requires internet access to retrieve model and weights.
            encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', trust_repo=True)
        encoder = encoder.to(device).eval()
    transform = transforms.Compose(steps)

    @torch.no_grad()
    def extract(split):
        ds = datasets.ImageFolder(DATA / split, transform=transform)
        if ds.classes != CLASSES:
            raise ValueError(f'{split}: expected {CLASSES}, got {ds.classes}')
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        features, labels = [], []
        for x, y in loader:
            z = x.flatten(1) if encoder is None else encoder(x.to(device))
            features.append(z.cpu().numpy())
            labels.append(y.numpy())
        X = normalize(np.concatenate(features).astype(np.float32))
        y = np.concatenate(labels)
        print(f'{split}: {X.shape}, class counts {np.bincount(y, minlength=2)}')
        return X, y

    print('Feature type:', args.features, '| Device:', device)
    X_train, y_train = extract('train')
    X_val, y_val = extract('valid')
    best_model = None
    best_f1 = -1.0
    for k in [1, 3, 5, 7, 9, 11, 15]:
        if k > len(y_train):
            continue
        model = KNeighborsClassifier(n_neighbors=k, metric='cosine', algorithm='brute', n_jobs=-1)
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = f1_score(y_val, pred, labels=[0, 1], average='macro', zero_division=0)
        print(f'K={k:2d} | val accuracy {(y_val==pred).mean():.4f} | val macro F1 {score:.4f}', flush=True)
        if score > best_f1:
            best_model, best_f1 = model, score
    print(f'Best K: {best_model.n_neighbors}; validation macro F1: {best_f1:.4f}')
    X_test, y_test = extract('test')
    pred = best_model.predict(X_test)
    print(f'\nTest accuracy: {(y_test==pred).mean():.4f}')
    print(classification_report(y_test, pred, labels=[0, 1], target_names=CLASSES, digits=4, zero_division=0))
    print('Confusion matrix (rows=true, columns=predicted):\n', confusion_matrix(y_test, pred, labels=[0, 1]))
    output = ROOT / f'knn_{args.features}.joblib'
    joblib.dump(best_model, output)
    print('Saved:', output)


if __name__ == '__main__':
    main()
