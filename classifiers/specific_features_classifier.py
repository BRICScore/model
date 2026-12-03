import itertools
from typing import Optional
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.svm import SVC

import torch
from torch import nn
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix

import json
import os

FEATURES_PATH = './data/features'
CLEAN_PATH = '/data/clean'
RAW_PATH = '/data/raw'
EPOCHS = 5_000

class FeatureData():
    def __init__(self):
        self.feature_files = []
        self.feature_colors = []
        self.features: np.ndarray = np.array([])
        self.feature_count: Optional[int] = None
        self.features_scaled: np.ndarray = np.array([])

        self.feature_index = 0
        self.feature_keys = {}
        self.person_colors = {} # dictionary for colors of data points for different person labels
        self.person_indices = {} # dictionary holding arrays of indices in feature data for people
        self.person_initials = [] # array holding all ids for labels in legend

import argparse

def parse_k(value: str) -> int:
    try:
        k = int(value)
    except ValueError:
        print(f"Nieprawidłowa wartość k='{value}', ustawiam k = 2")
        return 2
    if not 1 <= k <= 5:
        print(f"k={k} poza zakresem 1-5, ustawiam k = 2")
        return 2
    return k

def parse_features_line(line, feature_data, filename, metadata, chosen_label):
    feature_vector = []
    temp = filename.split('_') # TODO

    person = str(metadata[chosen_label])

    for key in line:
        if isinstance(line[key], list):
            for val in line[key]:
                feature_vector.append(val)
        elif isinstance(line[key], str):
            # print(f"{line[key]}")
            person = line[key]
        else:
            feature_vector.append(line[key])
    if person not in feature_data.person_initials:
        feature_data.person_initials.append(person)
        color = random.randrange(0, 2**24)
        hex_color = hex(color)
        color_part = hex_color[2:]
        while len(color_part) < 6:
                color_part = "0" + color_part
        rand_color = "#" + color_part
        feature_data.person_colors[person] = rand_color
        feature_data.person_indices[person] = []
    feature_data.person_indices[person].append(feature_data.feature_index)
    feature_data.feature_index += 1
    return feature_vector

def feature_loading(feature_data, chosen_label="person_id"):
    features = []
    last_filename: str = 'extracted_features.jsonl'
    with os.scandir(FEATURES_PATH) as es:
        metadata: dict
        for e in es:
            print(e.name)
            if e.is_file() and e.name.endswith('.jsonl'):
                last_filename = e.name
                with open(e.path, encoding='utf-8') as file:
                    record = file.readline()
                    metadata = json.loads(record)
                    for key in metadata:
                        print(f"{key}")
                    chosen_label = input("Choose a label to classify by: ")
                    break
    with os.scandir(FEATURES_PATH) as es:
        for e in es:
            print(e.name)
            if e.is_file() and e.name.endswith('.jsonl'):
                last_filename = e.name
                with open(e.path, encoding='utf-8') as file:
                    record = file.readline()
                    metadata = json.loads(record) # first row is metadata
                    record = file.readline()
                    while record:
                        json_record = json.loads(record)
                        feature_vector = parse_features_line(json_record, feature_data, e.name, metadata, chosen_label)
                        features.append(feature_vector)
                        record = file.readline()
    feature_data.feature_count = len(features[0])
    create_indices_for_features(feature_data, last_filename)
    npfeatures = np.array(features)
    feature_data.features_scaled = StandardScaler().fit_transform(npfeatures)
    return np.array(npfeatures)

def create_indices_for_features(feature_data, filename):
    record = None
    with open(FEATURES_PATH+'/'+filename, "r") as file:
        record = file.readline() #skip metadata
        record = file.readline()
    i = 0
    json_line = json.loads(record)
    for key in json_line:
        if isinstance(json_line[key], list):
            index = 1
            for val in json_line[key]:
                feature_data.feature_keys[i] = key + str(index)
                index += 1
                i += 1
        else:
            feature_data.feature_keys[i] = key
            i += 1

def establish_best_features(feature_data: FeatureData, cov: np.ndarray, top_k: int = 10, label: str = "person_id") -> tuple[tuple[int, int], float]:
    n = feature_data.features.shape[1]
    names = feature_data.feature_keys
    results = []

    for i in range(n):
        for j in range(i + 1, n):
            val = cov[i, i] + cov[j, j] + 2 * cov[i, j]
            results.append(((i, j), val))

    results.sort(key=lambda x: x[1], reverse=True)

    print(f"Top {top_k} par cech:")
    for rank, ((i, j), val) in enumerate(results[:top_k], start=1):
        print(f"{rank:2d}. {names[i]} {i} + {names[j]} {j}  value = {val:.6f}")

    best_pair, best_value = results[0]
    return best_pair, best_value

from itertools import combinations

def establish_best_features2(feature_data: FeatureData, top_k: int = 10, k: int = 2,
                             label_name: str = "person\\_id") -> tuple[tuple[int, ...], float]:
    X = np.asarray(feature_data.features_scaled, dtype=float)
    n_features = X.shape[1]
    names = feature_data.feature_keys
    global_mean = X.mean(axis=0)

    S_w = np.zeros((n_features, n_features))
    S_b = np.zeros((n_features, n_features))

    for person in feature_data.person_initials:
        idx = feature_data.person_indices[person]
        X_c = X[idx]
        if len(X_c) == 0:
            continue
        mu_c = X_c.mean(axis=0)
        centered = X_c - mu_c
        S_w += centered.T @ centered
        diff = (mu_c - global_mean).reshape(-1, 1)
        S_b += len(X_c) * (diff @ diff.T)

    eps = 1e-9 * np.trace(S_w) / n_features
    results = []

    for combo in combinations(range(n_features), k):
        sel = np.ix_(combo, combo)
        Sw_k = S_w[sel] + eps * np.eye(k)
        Sb_k = S_b[sel]
        val = float(np.trace(np.linalg.solve(Sw_k, Sb_k)))
        results.append((combo, val))

    results.sort(key=lambda x: x[1], reverse=True)

    print(f"Top {top_k} kombinacji {k} cech (kryterium Fishera):")
    for rank, (combo, val) in enumerate(results[:top_k], start=1):
        label = " + ".join(f"{names[i]} {i}" for i in combo)
        print(f"{rank:2d}. {label}  value = {val:.6f}")

    # --- gotowa tabela LaTeX do wklejenia ---
    fmt = lambda v: f"{v:.4f}".replace(".", ",")
    tex = lambda s: str(s).replace("_", "\\_")
    print("\n% --- TABELA DO SKOPIOWANIA ---")
    print("\\begin{table}[H]")
    print("    \\centering")
    print(f"    \\caption{{Najlepsze kombinacje {k} cech według kryterium Fishera -- etykieta \\texttt{{{label_name}}}}}")
    print("    \\small")
    print("    \\begin{tabular}{|c|>{\\raggedright\\arraybackslash}p{0.65\\textwidth}|r|}")
    print("        \\hline")
    print("        \\textbf{Nr} & \\textbf{Kombinacja cech} & \\textbf{$J$} \\\\")
    print("        \\hline")
    for rank, (combo, val) in enumerate(results[:top_k], start=1):
        feats = ", ".join(f"\\texttt{{{tex(names[i])}}}" for i in combo)
        print(f"        {rank} & {feats} & {fmt(val)} \\\\")
        print("        \\hline")
    print("    \\end{tabular}")
    print("\\end{table}")
    print("% --- KONIEC TABELI ---")

    best_combo, best_value = results[0]
    return best_combo, best_value

def SVM_classification(feature_data: FeatureData, best_pair: tuple[int, int]):
    one, two = feature_data.feature_keys[best_pair[0]], feature_data.feature_keys[best_pair[1]]
    print("Best features are:", f"{one} and {two}")
    X = feature_data.features[:,np.array([best_pair[0], best_pair[1]])]
    print(X)
    for pair in list(itertools.combinations(feature_data.person_initials, 2)):
        person1, person2 = pair
        records1 = X[feature_data.person_indices[person1]]
        labels1 = [person1 for record in records1]
        records2 = X[feature_data.person_indices[person2]]
        labels2 = [person2 for record in records2]
        # columns are the 2 reduced features
        cut_x = np.concatenate((records1, records2), axis=0)
        y = np.concatenate((labels1, labels2), axis=0)

        svm = SVC(kernel="linear", C=1)
        svm.fit(cut_x,y)

        DecisionBoundaryDisplay.from_estimator(
            svm,
            cut_x,
            response_method="predict",
            alpha=0.8,
            cmap="Pastel1",
            xlabel="x",
            ylabel="y"
        )

        W=svm.coef_[0]
        I=svm.intercept_
        a = -W[0]/W[1]
        b = I[0]/W[1]

        line_x = np.linspace(np.min(cut_x[:,0]), np.max(cut_x[:,0]), num=10)
        line_y = [a*x - b for x in line_x]
        plt.plot(line_x, line_y, "--", c="k")
        x_pad = (np.max(cut_x[:,0]) - np.min(cut_x[:,0])) * 0.05
        y_pad = (np.max(cut_x[:,1]) - np.min(cut_x[:,1])) * 0.05

        plt.xlim(np.min(cut_x[:,0]) - x_pad, np.max(cut_x[:,0]) + x_pad)
        plt.ylim(np.min(cut_x[:,1]) - y_pad, np.max(cut_x[:,1]) + y_pad)

        y_pred = svm.predict(cut_x)
        length_y = len(y_pred)
        counter = 0
        for i in range(length_y):
            if y[i] == y_pred[i]:
                counter += 1
        
        print(f"Accuracy for {person1} and {person2}: {(counter/length_y)*100:.2f}%")

        plt.title(f"{person1} and {person2} divided by linear SVM")
        plt.scatter(records1[:, 0], records1[:, 1], c="red")
        plt.scatter(records2[:, 0], records2[:, 1], c="blue")
        plt.legend(["Dividing line", person1, person2])
        plt.xlabel(one)
        plt.ylabel(two)
        plt.show()

def create_person_map(identifier_list):
    label_assignment = {}
    i = 0
    for identifier in identifier_list:
        label_assignment[identifier] = i
        i += 1
    return label_assignment

def NN_classification(feature_data: FeatureData, best_pair: tuple[int, int]) -> None:
    cut_features = torch.tensor(feature_data.features[:,np.array([best_pair[0], best_pair[1]])])
    temp_labels = np.zeros(cut_features.shape[0])
    person_label_map = create_person_map(identifier_list=feature_data.person_initials)
    people_count = 0
    for person in feature_data.person_initials:
        people_count += 1
        for index in feature_data.person_indices[person]:
            temp_labels[index] = person_label_map[person]
    print(temp_labels)
    scaler = StandardScaler()
    ##X = torch.tensor(scaler.fit_transform(feature_data.features[:,np.array([best_pair[0], best_pair[1]])]), dtype=torch.float32)
    X = torch.tensor(feature_data.features[:,np.array([best_pair[0], best_pair[1]])], dtype=torch.float32)
    y = torch.tensor(temp_labels, dtype=torch.long)

    class FullyConnectedNNclassifier(nn.Module):
        def __init__(self, no_of_classes):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(2, 6),
                nn.ReLU(),
                nn.Linear(6,10),
                nn.ReLU(),
                nn.Linear(10, no_of_classes)
            )

        def forward(self, x):
            return self.net(x) 
    model = FullyConnectedNNclassifier(no_of_classes=people_count)

    # ---- loss + optimizer ----
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # ---- training loop ----
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
    
        outputs = model(X)
        loss = criterion(outputs, y)
    
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    with torch.no_grad():
        logits = model(X)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        print(f"Model accuracy is: {acc.item()}")

        cm = confusion_matrix(y.numpy(), preds.numpy())
        print(cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="Blues")

        plt.title("Confusion Matrix")
        plt.show()

        correct = (y == preds)
        plt.figure(figsize=(6,5))

        # plot all classes
        for i, person in enumerate(feature_data.person_initials):
            plt.scatter(
                X[y == i, 0],
                X[y == i, 1],
                color=feature_data.person_colors[person],
                label=person,
                edgecolor="k",
                alpha=0.7
            )

        # overlay misclassified points
        plt.scatter(
            X[~correct, 0],
            X[~correct, 1],
            facecolors="none",
            edgecolors="black",
            s=120,
            linewidths=1,
            label="Misclassified"
        )

        plt.legend()
        plt.xlabel(feature_data.feature_keys[best_pair[0]])
        plt.ylabel(feature_data.feature_keys[best_pair[1]])
        plt.title("Classes + Misclassified Points for chosen best 2 features")
        plt.show()

def choose_class_features(feature_data, best_combo, k: int = 2) -> tuple[int, ...]:
    if feature_data.feature_count is None:
        feature_data.feature_count = 0
    for i in range(feature_data.feature_count):
        print(f"{feature_data.feature_keys[i]}, {i}")

    example = " ".join(["x", "y", "z", "w", "v"][:k])
    best_names = ", ".join(feature_data.feature_keys[i] for i in best_combo)
    raw = input(f'Pick {k} features: "{example}". If none are picked, the best ones are used ({best_names}): ')

    try:
        chosen = tuple(int(c) for c in raw.split())
    except ValueError:
        print("Invalid input, using the best features.")
        return tuple(best_combo)

    if len(chosen) != k:
        if chosen:
            print(f"Expected {k} features, got {len(chosen)}. Using the best features.")
        return tuple(best_combo)
    if len(set(chosen)) != k:
        print("Features must be different. Using the best features.")
        return tuple(best_combo)
    if any(not 0 <= i < feature_data.feature_count for i in chosen):
        print(f"Indices must be between 0 and {feature_data.feature_count - 1}. Using the best features.")
        return tuple(best_combo)

    return chosen

def specific_features_classifier():
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=parse_k, default=2,
                        help="Liczba cech w kombinacji (1-5, domyślnie 2)")
    args = parser.parse_args()
    k = args.k
    feature_data = FeatureData()

    feature_data.features = feature_loading(feature_data)
    cov_matrix = np.cov(feature_data.features_scaled, rowvar=False)
    best_combo, best_value = establish_best_features(feature_data=feature_data, cov=cov_matrix)
    # SVM_classification(feature_data=feature_data, best_pair=best_pair)

    chosen_combo = choose_class_features(feature_data=feature_data, best_combo=best_combo, k=k)

    if k == 2:
        NN_classification(feature_data=feature_data, best_pair=(chosen_combo[0],chosen_combo[1]))

def main():
    specific_features_classifier()

if __name__ == "__main__":
    main()  