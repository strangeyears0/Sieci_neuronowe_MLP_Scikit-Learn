import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import MinMaxScaler
import warnings

warnings.filterwarnings('ignore') # Clean output

def run_experiments():
    # 3. Import data
    print("Loading data...")
    # Attempt to detect header
    df_check = pd.read_csv('data.csv', nrows=1, header=None)
    first_val = df_check.iloc[0, 1]
    
    if isinstance(first_val, str) and 'd' in first_val.lower() and 'i' in first_val.lower(): # crude "diagnosis" check
         df = pd.read_csv('data.csv')
    else:
         df = pd.read_csv('data.csv', header=None)

    print(f"Data shape: {df.shape}")

    # 4. Preprocessing
    # Remove ID and separate Target
    if 'id' in df.columns: # content-based header
        print("Dropping 'id' column found by name.")
        if 'Unnamed: 32' in df.columns:
             df.drop('Unnamed: 32', axis=1, inplace=True)
        df.drop('id', axis=1, inplace=True)
        y_col = 'diagnosis'
        X = df.drop('diagnosis', axis=1)
        y = df['diagnosis']
    else: # integer columns
        print("Dropping column 0 (assumed 'id').")
        X = df.drop([0, 1], axis=1) # Drop ID(0) and Diagnosis(1) from X
        y = df[1]

    # Encode diagnosis: 0 - M, 1 - B
    # Verify values
    unique_vals = y.unique()
    print(f"Diagnosis unique values: {unique_vals}")
    
    # Prompt: 0 - M, 1 - B
    y_encoded = y.map({'M': 0, 'B': 1}).to_numpy()
    
    # If mapping failed (nans), maybe they are already 0/1 or different format?
    if np.isnan(y_encoded).any():
        print("Warning: NaNs in target after mapping. Checking raw values.")
        # Fallback if already numeric?
        # But assuming strictly M/B as per standard dataset
        pass

    # 6. Save diagnosis to numpy vector, others to matrix
    # (Done above: y_encoded is numpy, X needs conversion)
    
    # 5. Scale features 0-1
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X) # to_numpy() happens inside or returns numpy
    
    print(f"X shape: {X_scaled.shape}, y shape: {y_encoded.shape}")

    # 8. Experiments
    # Metric: balanced_accuracy
    metric = 'balanced_accuracy'

    # a. Hidden Layer Sizes
    print("\n--- Experiment A: Hidden Layer Sizes ---")
    layer_sizes = [(30,), (30, 30), (60,), (60, 60), (100,), (10, 50), (5,)]
    results_a = []
    
    for size in layer_sizes:
        clf = MLPClassifier(hidden_layer_sizes=size, random_state=42, max_iter=1000)
        # 5-fold cross validation is standard
        scores = cross_val_score(clf, X_scaled, y_encoded, cv=5, scoring=metric)
        mean_score = scores.mean()
        results_a.append(mean_score)
        print(f"Size {size}: {mean_score:.4f}")

    # Define a color palette
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(layer_sizes)))

    # Plot A
    plt.figure(figsize=(10, 6))
    bars = plt.bar([str(s) for s in layer_sizes], results_a, color=colors)
    plt.title('Effect of Hidden Layer Sizes on Balanced Accuracy')
    plt.xlabel('Hidden Layer Sizes')
    plt.ylabel('Balanced Accuracy')
    plt.xticks(rotation=45)
    plt.ylim(0.7, 1.0)
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.4f'))
    plt.grid(axis='y', alpha=0.7)
    plt.tight_layout()
    plt.savefig('exp_a_layers.png')
    print("Saved exp_a_layers.png")

    # Select best
    best_idx_a = np.argmax(results_a)
    best_size = layer_sizes[best_idx_a]
    print(f"Best size: {best_size}")

    # b. Activation Functions
    print("\n--- Experiment B: Activation Functions ---")
    activations = ['identity', 'logistic', 'tanh', 'relu']
    results_b = []

    for act in activations:
        clf = MLPClassifier(hidden_layer_sizes=best_size, activation=act, random_state=42, max_iter=1000)
        scores = cross_val_score(clf, X_scaled, y_encoded, cv=5, scoring=metric)
        mean_score = scores.mean()
        results_b.append(mean_score)
        print(f"Activation {act}: {mean_score:.4f}")

    # Plot B
    colors_b = plt.cm.plasma(np.linspace(0, 0.9, len(activations)))
    plt.figure(figsize=(8, 5))
    plt.bar(activations, results_b, color=colors_b)
    plt.title(f'Effect of Activation Function (Size={best_size})')
    plt.xlabel('Activation')
    plt.ylabel('Balanced Accuracy')
    plt.ylim(0.7, 1.0)
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.4f'))
    plt.grid(axis='y', alpha=0.7)
    plt.tight_layout()
    plt.savefig('exp_b_activation.png')
    print("Saved exp_b_activation.png")

    best_idx_b = np.argmax(results_b)
    best_act = activations[best_idx_b]
    print(f"Best activation: {best_act}")

    # c. Solvers
    print("\n--- Experiment C: Solvers ---")
    solvers = ['lbfgs', 'sgd', 'adam']
    results_c = []

    for solv in solvers:
        clf = MLPClassifier(hidden_layer_sizes=best_size, activation=best_act, solver=solv, random_state=42, max_iter=2000) # Increased max_iter for solvers like sgd
        scores = cross_val_score(clf, X_scaled, y_encoded, cv=5, scoring=metric)
        mean_score = scores.mean()
        results_c.append(mean_score)
        print(f"Solver {solv}: {mean_score:.4f}")

    # Plot C
    colors_c = plt.cm.magma(np.linspace(0, 0.9, len(solvers)))
    plt.figure(figsize=(8, 5))
    plt.bar(solvers, results_c, color=colors_c)
    plt.title(f'Effect of Solver (Size={best_size}, Act={best_act})')
    plt.xlabel('Solver')
    plt.ylabel('Balanced Accuracy')
    plt.ylim(0.7, 1.0)
    plt.gca().yaxis.set_major_formatter(plt.FormatStrFormatter('%.4f'))
    plt.grid(axis='y', alpha=0.7)
    plt.tight_layout()
    plt.savefig('exp_c_solver.png')
    print("Saved exp_c_solver.png")

    print("\nExperiments completed.")

if __name__ == "__main__":
    run_experiments()