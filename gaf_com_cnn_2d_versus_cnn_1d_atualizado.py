# -*- coding: utf-8 -*-
"""
Comparacao experimental: GAF + CNN 2D versus CNN 1D
====================================================

Este codigo compara duas estrategias de extracao de caracteristicas em series
temporais multivariadas:

1. CNN 1D aplicada diretamente a serie temporal multivariada.
2. Gramian Angular Field (GAF) + CNN 2D, em que cada variavel temporal e
   convertida em uma imagem GAF e as imagens sao empilhadas como canais.

O script gera uma base sintetica binaria, treina os dois modelos com o mesmo
split treino/teste e exporta metricas comparativas.

Dependencias:
    pip install numpy pandas matplotlib scikit-learn torch

Exemplo de execucao:
    python comparacao_gaf_cnn2d_vs_cnn1d_atualizado.py --epochs 10

Saidas geradas:
    resultados_gaf_vs_cnn1d/resultados_comparacao.csv
    resultados_gaf_vs_cnn1d/curvas_loss.png
    resultados_gaf_vs_cnn1d/exemplo_gaf.png
    resultados_gaf_vs_cnn1d/matriz_confusao_cnn1d.csv
    resultados_gaf_vs_cnn1d/matriz_confusao_gaf_cnn2d.csv
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


# ==========================================================
# 1. UTILITARIOS
# ==========================================================


def configurar_threads_torch(n_threads: int) -> None:
    """Evita excesso de threads em CPU, o que pode deixar convolucoes pequenas lentas."""
    if n_threads > 0:
        torch.set_num_threads(n_threads)
        try:
            torch.set_num_interop_threads(max(1, min(n_threads, 2)))
        except RuntimeError:
            pass


def definir_semente(seed: int) -> None:
    """Define sementes para maior reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def obter_dispositivo() -> torch.device:
    """Seleciona GPU quando disponivel."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sincronizar_se_cuda(device: torch.device) -> None:
    """Sincroniza GPU para medicao correta de tempo."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def contar_parametros(model: nn.Module) -> int:
    """Conta parametros treinaveis."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==========================================================
# 2. DADOS SINTETICOS MULTIVARIADOS
# ==========================================================


def gerar_series_temporais_multivariadas(
    n_samples: int,
    seq_len: int,
    n_features: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gera um dataset sintetico para classificacao binaria.

    Formato retornado:
        X: (amostras, variaveis, tempo)
        y: (amostras,)

    Classe 0: padroes periodicos suaves.
    Classe 1: frequencias diferentes, mais ruido e pulso local.
    """
    rng = np.random.default_rng(seed)
    tempo = np.linspace(0, 8, seq_len)

    X: List[np.ndarray] = []
    y: List[int] = []

    for i in range(n_samples):
        if i < n_samples // 2:
            label = 0
            sinais = [
                np.sin(tempo) + rng.normal(0, 0.05, seq_len),
                np.cos(tempo) + rng.normal(0, 0.05, seq_len),
                np.sin(2.0 * tempo) + rng.normal(0, 0.05, seq_len),
            ]
        else:
            label = 1
            sinais = [
                np.sin(1.5 * tempo) + rng.normal(0, 0.15, seq_len),
                np.cos(2.0 * tempo) + rng.normal(0, 0.15, seq_len),
                np.sin(3.0 * tempo) + rng.normal(0, 0.15, seq_len),
            ]

            inicio = seq_len // 3
            fim = inicio + max(3, seq_len // 10)
            sinais[0][inicio:fim] += 0.8
            sinais[2][inicio:fim] -= 0.5

        # Caso n_features > 3, cria variaveis adicionais derivadas.
        while len(sinais) < n_features:
            idx = len(sinais)
            base = sinais[idx % 3]
            derivado = base + rng.normal(0, 0.03 * (idx + 1), seq_len)
            sinais.append(derivado)

        X.append(np.vstack(sinais[:n_features]))
        y.append(label)

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)


# ==========================================================
# 3. NORMALIZACAO E GAF
# ==========================================================


def normalizar_por_amostra_variavel(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normaliza cada amostra e cada variavel para o intervalo [-1, 1].

    Esta estrategia e comum em GAF, pois a transformacao usa arccos(x), exigindo
    valores no intervalo [-1, 1]. A mesma versao normalizada e usada na CNN 1D,
    mantendo a comparacao controlada.
    """
    minimo = X.min(axis=2, keepdims=True)
    maximo = X.max(axis=2, keepdims=True)
    X_norm = 2.0 * (X - minimo) / (maximo - minimo + eps) - 1.0
    return np.clip(X_norm, -1.0, 1.0).astype(np.float32)


def transformar_gaf_multivariado(
    X_norm: np.ndarray,
    metodo: str = "summation",
) -> Tuple[np.ndarray, float]:
    """
    Converte series temporais multivariadas em imagens GAF multicanais.

    Entrada:
        X_norm: (amostras, variaveis, tempo), normalizado em [-1, 1]

    Saida:
        X_gaf: (amostras, variaveis, tempo, tempo)

    GASF:
        G[i,j] = cos(phi_i + phi_j)

    GADF:
        G[i,j] = sin(phi_i - phi_j)
    """
    if metodo not in {"summation", "difference"}:
        raise ValueError("metodo deve ser 'summation' ou 'difference'.")

    n_samples, n_features, seq_len = X_norm.shape
    X_flat = X_norm.reshape(n_samples * n_features, seq_len)
    X_flat = np.clip(X_flat, -1.0, 1.0)

    inicio = time.perf_counter()

    phi = np.arccos(X_flat)
    if metodo == "summation":
        X_gaf = np.cos(phi[:, :, None] + phi[:, None, :])
    else:
        X_gaf = np.sin(phi[:, :, None] - phi[:, None, :])

    tempo_transformacao = time.perf_counter() - inicio

    X_gaf = X_gaf.reshape(n_samples, n_features, seq_len, seq_len)
    return X_gaf.astype(np.float32), tempo_transformacao


# ==========================================================
# 4. DATA LOADERS
# ==========================================================


def criar_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# ==========================================================
# 5. MODELOS
# ==========================================================


class CNN1D(nn.Module):
    """CNN 1D aplicada diretamente a serie temporal multivariada."""

    def __init__(self, n_features: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),

            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN2DGAF(nn.Module):
    """CNN 2D aplicada a imagem GAF multicanal."""

    def __init__(self, n_channels: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ==========================================================
# 6. TREINAMENTO E AVALIACAO
# ==========================================================


def treinar_modelo(
    model: nn.Module,
    train_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    device: torch.device,
) -> Tuple[nn.Module, List[float], float]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model.to(device)

    losses: List[float] = []

    sincronizar_se_cuda(device)
    inicio = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        n_total = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            loss_total += loss.item() * batch_x.size(0)
            n_total += batch_x.size(0)

        loss_medio = loss_total / max(n_total, 1)
        losses.append(loss_medio)
        print(f"Epoca {epoch:02d}/{epochs} | Loss: {loss_medio:.6f}", flush=True)

    sincronizar_se_cuda(device)
    tempo_treinamento = time.perf_counter() - inicio
    return model, losses, tempo_treinamento


def predizer(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    y_true_list: List[np.ndarray] = []
    y_prob_list: List[np.ndarray] = []

    sincronizar_se_cuda(device)
    inicio = time.perf_counter()

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.softmax(logits, dim=1)

            y_true_list.append(batch_y.cpu().numpy())
            y_prob_list.append(probs.cpu().numpy())

    sincronizar_se_cuda(device)
    tempo_inferencia = time.perf_counter() - inicio

    y_true = np.concatenate(y_true_list)
    y_prob = np.concatenate(y_prob_list)
    return y_true, y_prob, tempo_inferencia


def calcular_metricas(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = y_prob.argmax(axis=1)
    n_classes = y_prob.shape[1]

    average = "binary" if n_classes == 2 else "macro"

    metricas: Dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    try:
        if n_classes == 2:
            metricas["auc_roc"] = roc_auc_score(y_true, y_prob[:, 1])
            metricas["auc_pr"] = average_precision_score(y_true, y_prob[:, 1])
        else:
            metricas["auc_roc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            metricas["auc_pr"] = np.nan
    except ValueError:
        metricas["auc_roc"] = np.nan
        metricas["auc_pr"] = np.nan

    return metricas


def avaliar_modelo(
    nome_modelo: str,
    model: nn.Module,
    test_loader: DataLoader,
    tempo_treinamento: float,
    tempo_transformacao_gaf: float,
    parametros: int,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray]:
    y_true, y_prob, tempo_inferencia = predizer(model, test_loader, device)
    y_pred = y_prob.argmax(axis=1)

    metricas = calcular_metricas(y_true, y_prob)
    metricas.update(
        {
            "modelo": nome_modelo,
            "tempo_transformacao_gaf_s": tempo_transformacao_gaf,
            "tempo_treinamento_s": tempo_treinamento,
            "tempo_inferencia_s": tempo_inferencia,
            "tempo_inferencia_ms_por_amostra": 1000.0 * tempo_inferencia / len(y_true),
            "parametros_treinaveis": parametros,
        }
    )

    matriz = confusion_matrix(y_true, y_pred)
    return metricas, matriz


# ==========================================================
# 7. EXPORTACAO
# ==========================================================


def salvar_curvas_loss(loss_1d: List[float], loss_2d: List[float], caminho: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_1d) + 1), loss_1d, marker="o", label="CNN 1D")
    plt.plot(range(1, len(loss_2d) + 1), loss_2d, marker="s", label="GAF + CNN 2D")
    plt.xlabel("Epoca")
    plt.ylabel("Loss de treino")
    plt.title("Comparacao das curvas de loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho, dpi=200)
    plt.close()


def salvar_exemplo_gaf(X_gaf: np.ndarray, caminho: Path) -> None:
    plt.figure(figsize=(5, 5))
    plt.imshow(X_gaf[0, 0], cmap="rainbow")
    plt.title("Exemplo de GAF - canal 1")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(caminho, dpi=200)
    plt.close()


# ==========================================================
# 8. EXECUCAO PRINCIPAL
# ==========================================================


def executar_experimento(args: argparse.Namespace) -> None:
    configurar_threads_torch(args.torch_threads)
    definir_semente(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = obter_dispositivo()

    print("=" * 72, flush=True)
    print("Comparacao: GAF + CNN 2D versus CNN 1D", flush=True)
    print("=" * 72, flush=True)
    print(f"Dispositivo: {device}", flush=True)
    if device.type == "cpu":
        print(f"Threads PyTorch CPU: {torch.get_num_threads()}", flush=True)
    print(f"Amostras: {args.n_samples}", flush=True)
    print(f"Tamanho da janela: {args.seq_len}", flush=True)
    print(f"Variaveis: {args.n_features}", flush=True)
    print(f"Epocas: {args.epochs}", flush=True)
    print("=" * 72, flush=True)

    # Dados
    X, y = gerar_series_temporais_multivariadas(
        n_samples=args.n_samples,
        seq_len=args.seq_len,
        n_features=args.n_features,
        seed=args.seed,
    )
    X_norm = normalizar_por_amostra_variavel(X)
    n_classes = int(len(np.unique(y)))

    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    y_train = y[train_idx]
    y_test = y[test_idx]

    print(f"Shape original: {X.shape}  # (amostras, variaveis, tempo)", flush=True)
    print(f"Shape normalizado para CNN 1D: {X_norm.shape}", flush=True)

    # Pipeline A: CNN 1D
    print("\n" + "-" * 72, flush=True)
    print("Pipeline A: CNN 1D", flush=True)
    print("-" * 72, flush=True)

    X1d_train = X_norm[train_idx]
    X1d_test = X_norm[test_idx]

    train_loader_1d = criar_loader(X1d_train, y_train, args.batch_size, shuffle=True)
    test_loader_1d = criar_loader(X1d_test, y_test, args.batch_size, shuffle=False)

    model_1d = CNN1D(n_features=args.n_features, n_classes=n_classes)
    parametros_1d = contar_parametros(model_1d)
    print(f"Parametros treinaveis CNN 1D: {parametros_1d}", flush=True)

    model_1d, loss_1d, tempo_treino_1d = treinar_modelo(
        model=model_1d,
        train_loader=train_loader_1d,
        epochs=args.epochs,
        learning_rate=args.lr,
        device=device,
    )

    metricas_1d, matriz_1d = avaliar_modelo(
        nome_modelo="CNN 1D",
        model=model_1d,
        test_loader=test_loader_1d,
        tempo_treinamento=tempo_treino_1d,
        tempo_transformacao_gaf=0.0,
        parametros=parametros_1d,
        device=device,
    )

    # Pipeline B: GAF + CNN 2D
    print("\n" + "-" * 72, flush=True)
    print("Pipeline B: GAF + CNN 2D", flush=True)
    print("-" * 72, flush=True)

    X_gaf, tempo_gaf = transformar_gaf_multivariado(X_norm, metodo=args.gaf_method)
    print(f"Shape GAF: {X_gaf.shape}  # (amostras, canais, altura, largura)", flush=True)
    print(f"Tempo de transformacao GAF: {tempo_gaf:.6f} s", flush=True)

    X2d_train = X_gaf[train_idx]
    X2d_test = X_gaf[test_idx]

    train_loader_2d = criar_loader(X2d_train, y_train, args.batch_size, shuffle=True)
    test_loader_2d = criar_loader(X2d_test, y_test, args.batch_size, shuffle=False)

    model_2d = CNN2DGAF(n_channels=args.n_features, n_classes=n_classes)
    parametros_2d = contar_parametros(model_2d)
    print(f"Parametros treinaveis GAF + CNN 2D: {parametros_2d}", flush=True)

    model_2d, loss_2d, tempo_treino_2d = treinar_modelo(
        model=model_2d,
        train_loader=train_loader_2d,
        epochs=args.epochs,
        learning_rate=args.lr,
        device=device,
    )

    metricas_2d, matriz_2d = avaliar_modelo(
        nome_modelo="GAF + CNN 2D",
        model=model_2d,
        test_loader=test_loader_2d,
        tempo_treinamento=tempo_treino_2d,
        tempo_transformacao_gaf=tempo_gaf,
        parametros=parametros_2d,
        device=device,
    )

    # Resultados
    resultados = pd.DataFrame([metricas_1d, metricas_2d])
    ordem_colunas = [
        "modelo",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "auc_roc",
        "auc_pr",
        "tempo_transformacao_gaf_s",
        "tempo_treinamento_s",
        "tempo_inferencia_s",
        "tempo_inferencia_ms_por_amostra",
        "parametros_treinaveis",
    ]
    resultados = resultados[ordem_colunas]

    resultados.to_csv(output_dir / "resultados_comparacao.csv", index=False)
    np.savetxt(output_dir / "matriz_confusao_cnn1d.csv", matriz_1d, delimiter=",", fmt="%d")
    np.savetxt(output_dir / "matriz_confusao_gaf_cnn2d.csv", matriz_2d, delimiter=",", fmt="%d")
    salvar_curvas_loss(loss_1d, loss_2d, output_dir / "curvas_loss.png")
    salvar_exemplo_gaf(X_gaf, output_dir / "exemplo_gaf.png")

    print("\n" + "=" * 72, flush=True)
    print("RESULTADOS FINAIS", flush=True)
    print("=" * 72, flush=True)
    print(resultados.to_string(index=False), flush=True)
    print("\nArquivos salvos em:", output_dir.resolve(), flush=True)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compara GAF + CNN 2D versus CNN 1D em series temporais multivariadas."
    )
    parser.add_argument("--n-samples", type=int, default=300)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--n-features", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gaf-method", type=str, default="summation", choices=["summation", "difference"])
    parser.add_argument("--output-dir", type=str, default="resultados_gaf_vs_cnn1d")
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=max(1, min(4, os.cpu_count() or 1)),
        help="Numero de threads PyTorch em CPU. Use 2 ou 4 para evitar lentidao em convolucoes pequenas.",
    )
    return parser


if __name__ == "__main__":
    executar_experimento(construir_parser().parse_args())
