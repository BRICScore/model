import argparse
from itertools import combinations, islice

import numpy as np
import matplotlib.pyplot as plt

from specific_features_classifier import feature_loading, parse_k, choose_class_features, FeatureData


def build_numeric_labels(feature_data: FeatureData) -> np.ndarray:
    """Buduje wektor etykiet liczbowych z person_indices (klucze to wartości etykiety, np. '181')."""
    y = np.full(feature_data.features.shape[0], np.nan)
    for label in feature_data.person_initials:
        try:
            value = float(label)
        except (TypeError, ValueError):
            raise ValueError(f"Etykieta '{label}' nie jest liczbą - wczytana etykieta nie jest numeryczna "
                             f"(oczekiwano np. height lub weight)")
        y[np.asarray(feature_data.person_indices[label], dtype=int)] = value
    return y


def chunked(iterable, size):
    it = iter(iterable)
    while chunk := list(islice(it, size)):
        yield chunk


def adjusted_r2(r2: np.ndarray, n_samples: int, k: int) -> np.ndarray:
    return 1 - (1 - r2) * (n_samples - 1) / (n_samples - k - 1)


def r2_for_combos(S_xx, s_xy, var_y, combos: np.ndarray, eps: float) -> np.ndarray:
    k = combos.shape[1]
    S_k = S_xx[combos[:, :, None], combos[:, None, :]] + eps * np.eye(k)  # (M, k, k)
    c_k = s_xy[combos]                                                    # (M, k)
    sol = np.linalg.solve(S_k, c_k[..., None])[..., 0]
    return (c_k * sol).sum(axis=1) / var_y

def plot_combo(X: np.ndarray, y: np.ndarray, combo: tuple[int, ...], names) -> None:
    if len(combo) == 1:
        x = X[:, 0]
        a, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        plt.figure(figsize=(8, 6))
        plt.scatter(x, y, alpha=0.7)
        plt.plot(xs, a * xs + b, color="red", label="Dopasowanie liniowe")
        plt.xlabel(f"Feature {names[combo[0]]}")
        plt.ylabel("Etykieta")
        plt.legend()
    elif len(combo) == 2:
        plt.figure(figsize=(9, 7))
        sc = plt.scatter(X[:, 0], X[:, 1], c=y, cmap="viridis", alpha=0.8)
        plt.colorbar(sc, label="Etykieta")
        plt.xlabel(f"Feature {names[combo[0]]}")
        plt.ylabel(f"Feature {names[combo[1]]}")
    else:
        return

    plt.title("Cechy a etykieta liczbowa")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


def establish_best_features_regression(X: np.ndarray, y: np.ndarray, names, k: int = 2, top_k: int = 10,
                                       chunk_size: int = 50_000,
                                       label_name: str = "height") -> tuple[tuple[int, ...], float, callable]:
    n_samples, n_features = X.shape
    if n_samples <= k + 1:
        raise ValueError(f"Za mało próbek ({n_samples}) dla k={k}")

    # Kowariancja cech i etykiety liczona raz
    C = np.cov(np.column_stack([X, y]), rowvar=False)
    S_xx = C[:n_features, :n_features]
    s_xy = C[:n_features, n_features]
    var_y = C[n_features, n_features]
    eps = 1e-9 * np.trace(S_xx) / n_features

    best_adj, best_r2, best_combos = [], [], []
    for chunk in chunked(combinations(range(n_features), k), chunk_size):
        combos = np.array(chunk)
        r2 = r2_for_combos(S_xx, s_xy, var_y, combos, eps)
        r2_adj = adjusted_r2(r2, n_samples, k)

        m = min(top_k, len(r2_adj))
        top = np.argpartition(-r2_adj, m - 1)[:m]
        best_adj.append(r2_adj[top])
        best_r2.append(r2[top])
        best_combos.append(combos[top])

    adj = np.concatenate(best_adj)
    r2s = np.concatenate(best_r2)
    combos = np.concatenate(best_combos)
    order = np.argsort(-adj)[:top_k]

    print(f"Top {len(order)} kombinacji {k} cech (skorygowane R²):")
    for rank, o in enumerate(order, start=1):
        label = " + ".join(f"{names[i]} {i}" for i in combos[o])
        print(f"{rank:2d}. {label}  R²_adj = {adj[o]:.4f}  (R² = {r2s[o]:.4f})")

    # --- gotowa tabela LaTeX do wklejenia ---
    fmt = lambda v: f"{v:.4f}".replace(".", ",")
    tex = lambda s: str(s).replace("_", "\\_")
    print("\n% --- TABELA DO SKOPIOWANIA ---")
    print("\\begin{table}[H]")
    print("    \\centering")
    print(f"    \\caption{{Najlepsze kombinacje {k} cech według współczynnika determinacji -- "
          f"etykieta \\texttt{{{tex(label_name)}}} ($N = {n_samples}$ segmentów)}}")
    print(f"    \\label{{tab:r2-{label_name}}}")
    print("    \\small")
    print("    \\begin{tabular}{|c|>{\\raggedright\\arraybackslash}p{0.58\\textwidth}|r|r|}")
    print("        \\hline")
    print("        \\textbf{Nr} & \\textbf{Kombinacja cech} & \\textbf{$R^2$} & \\textbf{$R^2_{\\mathrm{adj}}$} \\\\")
    print("        \\hline")
    for rank, o in enumerate(order, start=1):
        feats = ", ".join(f"\\texttt{{{tex(names[i])}}}" for i in combos[o])
        print(f"        {rank} & {feats} & {fmt(r2s[o])} & {fmt(adj[o])} \\\\")
        print("        \\hline")
    print("    \\end{tabular}")
    print("\\end{table}")
    print("% --- KONIEC TABELI ---\n")

    def score(combo) -> tuple[float, float]:
        r2 = r2_for_combos(S_xx, s_xy, var_y, np.array([combo]), eps)
        return float(adjusted_r2(r2, n_samples, len(combo))[0]), float(r2[0])

    best_combo = tuple(int(i) for i in combos[order[0]])
    return best_combo, float(adj[order[0]]), score


def regression():
    parser = argparse.ArgumentParser(description="Wybór najlepszych cech dla etykiety liczbowej (R²)")
    parser.add_argument("-k", type=parse_k, default=2,
                        help="Liczba cech w kombinacji (1-5, domyślnie 2)")
    parser.add_argument("--top", type=int, default=10,
                        help="Ile najlepszych kombinacji wypisać (domyślnie 10)")
    parser.add_argument("--label", type=str, default="height",
                        help="Nazwa etykiety do podpisu tabeli (np. height, weight)")
    args = parser.parse_args()
    k = args.k

    feature_data = FeatureData()
    feature_data.features = feature_loading(feature_data)
    names = feature_data.feature_keys

    X_all = np.asarray(feature_data.features, dtype=float)
    y = build_numeric_labels(feature_data)

    mask = ~np.isnan(y)
    if not mask.all():
        print(f"Uwaga: {int((~mask).sum())} wierszy bez etykiety zostało pominiętych")
    X_all, y = X_all[mask], y[mask]

    best_combo, best_value, score = establish_best_features_regression(
        X_all, y, names, k=k, top_k=args.top, label_name=args.label)
    chosen_combo = choose_class_features(feature_data=feature_data, best_combo=best_combo, k=k)

    r2_adj, r2 = score(chosen_combo)
    print(f"\nWybrane cechy: {', '.join(names[i] for i in chosen_combo)}")
    print(f"R²_adj = {r2_adj:.4f}  (R² = {r2:.4f})")

    X = X_all[:, list(chosen_combo)]
    plot_combo(X, y, tuple(chosen_combo), names)

def main():
    regression()


if __name__ == "__main__":
    main()