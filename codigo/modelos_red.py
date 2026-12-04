# red CNN-LSTM
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

# crear red
def _red(canales, filtros, unidades, dropout, n_clases):
    import torch.nn as nn

    # capas CNN y LSTM
    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(canales, filtros, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(filtros, filtros, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
            self.lstm = nn.LSTM(filtros, unidades, batch_first=True)
            self.salida = nn.Sequential(nn.Dropout(dropout), nn.Linear(unidades, n_clases))

        # paso hacia adelante
        def forward(self, x):
            h = self.conv(x.transpose(1, 2))
            _, (hn, _) = self.lstm(h.transpose(1, 2))
            return self.salida(hn[-1])

    return Red()

# modelo CNN-LSTM
class CNNLSTM(BaseEstimator, ClassifierMixin):
    def __init__(self, filtros=32, unidades=32, dropout=0.2, lr=1e-3, epocas=15, lote=64, semilla=42, hilos=4):
        self.filtros = filtros
        self.unidades = unidades
        self.dropout = dropout
        self.lr = lr
        self.epocas = epocas
        self.lote = lote
        self.semilla = semilla
        self.hilos = hilos

    # entrenar
    def fit(self, X, y):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.semilla)
        torch.set_num_threads(self.hilos)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y).astype(np.int64)
        self.mu_ = X.mean(axis=(0, 1)).astype(np.float32)
        self.sd_ = (X.std(axis=(0, 1)) + 1e-6).astype(np.float32)
        Xt = torch.from_numpy((X - self.mu_) / self.sd_)
        yt = torch.from_numpy(yi)
        red = _red(X.shape[2], int(self.filtros), int(self.unidades), float(self.dropout), len(self.classes_))
        opt = torch.optim.Adam(red.parameters(), lr=float(self.lr))
        perdida = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(self.semilla)
        n = len(Xt)
        for _ in range(int(self.epocas)):
            red.train()
            orden = torch.randperm(n, generator=gen)
            for i in range(0, n, int(self.lote)):
                b = orden[i:i + int(self.lote)]
                opt.zero_grad()
                loss = perdida(red(Xt[b]), yt[b])
                loss.backward()
                opt.step()
        self.red_ = red
        return self

    # probabilidades
    def predict_proba(self, X):
        import torch
        X = (np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_
        self.red_.eval()
        salidas = []
        with torch.no_grad():
            for i in range(0, len(X), 1024):
                salidas.append(torch.softmax(self.red_(torch.from_numpy(X[i:i + 1024])), dim=1).numpy())
        return np.concatenate(salidas) if salidas else np.zeros((0, len(self.classes_)))

    # prediccion
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
