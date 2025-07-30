import os
import time
import joblib
import argparse

import lmdb
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

from data.lmdb import LMDBDataset
from data.lmdb_utils import prepare

parser = argparse.ArgumentParser()
parser.add_argument('--lmdb_addr', type=str, default='lmdb_data/LaMP-2-final', help="Path to the source LMDB dataset")
args = parser.parse_args()

def fit_and_sample_optimal_gmm(parameter_matrix, n_samples_to_generate=100, save_dir=None):
    """
    Fits a GMM to the data, finding the optimal number of components,
    and then samples new data points from it. Optimized for high-dimensional data.

    Args:
        parameter_matrix (np.ndarray): The data matrix where each row is a data point
                                      (e.g., a flattened model parameter vector).
                                      Shape: [n_models, n_features].
        n_samples_to_generate (int): The number of new samples to generate from the
                                     fitted GMM.
        save_dir (str, optional): Directory to save plots and models. Defaults to None.

    Returns:
        tuple: A tuple containing:
            - gmm_best (GaussianMixture): The fitted optimal GMM object.
            - new_samples (np.ndarray): The newly generated samples.
            - best_k (int): The optimal number of components found.
    """
    print(f"Input data shape: {parameter_matrix.shape}")

    # --- Step 1: Find the optimal number of components (k) using BIC ---
    # We will test a range of k values and choose the one with the lowest BIC.
    # For high-dimensional data, a wider, quasi-logarithmic search is efficient.
    
    k_range = [2, 4, 8, 16, 32, 64] # Better range for large datasets
    bic_scores = []
    
    print("\nFinding optimal number of components (using 'diag' covariance for speed)...")
    for k in k_range:
        start_time = time.time()
        gmm = GaussianMixture(
            n_components=k,
            # CRITICAL CHANGE: 'diag' is MUCH faster for high dimensions.
            # It assumes features are uncorrelated within a component.
            covariance_type='diag',
            random_state=42,
            n_init=10, # Number of initializations to perform. The best results are kept.
            reg_covar=1e-6
        )
        gmm.fit(parameter_matrix)
        bic_scores.append(gmm.bic(parameter_matrix))
        end_time = time.time()
        print(f"  k={k}, BIC = {bic_scores[-1]:.2f} (took {end_time - start_time:.2f} seconds)")

    # Find the best k (the one with the minimum BIC)
    best_k_index = np.argmin(bic_scores)
    best_k = k_range[best_k_index]
    print(f"\nOptimal number of components found: k = {best_k}")

    # Plot BIC scores for visualization
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, bic_scores, marker='o', linestyle='--')
    plt.title('BIC Scores for Different Numbers of GMM Components')
    plt.xlabel('Number of Components (k)')
    plt.ylabel('Bayesian Information Criterion (BIC)')
    plt.xticks(k_range)
    # Highlight the minimum BIC score
    plt.axvline(best_k, linestyle=':', color='r', label=f'Optimal k = {best_k}')
    plt.legend()
    plt.grid(True)
    
    # Save the plot if a directory is provided
    if save_dir:
        save_path = os.path.join(save_dir, 'bic_scores.png')
        plt.savefig(save_path)
        print(f"BIC plot saved to {save_path}")
    plt.show()

    # --- Step 2: Fit the optimal GMM ---
    print(f"\nFitting final GMM with {best_k} components...")
    gmm_best = GaussianMixture(
        n_components=best_k,
        covariance_type='diag', # Use 'diag' here as well
        random_state=42,
        n_init=10
    )
    gmm_best.fit(parameter_matrix)
    print("Optimal GMM fitted successfully.")

    # --- Step 3: Sample from the fitted GMM ---
    print(f"\nGenerating {n_samples_to_generate} new samples from the fitted GMM...")
    new_samples, _ = gmm_best.sample(n_samples=n_samples_to_generate)
    print(f"Shape of generated samples: {new_samples.shape}")
    
    return gmm_best, new_samples, best_k


if __name__ == '__main__':
    # --- Create Experiment Directory ---
    # Strip trailing slashes to prevent creating nested folders
    exp_dir = args.lmdb_addr.rstrip('/') + '-GMM'
    os.makedirs(exp_dir, exist_ok=True)
    print(f"Experiment directory created at: {exp_dir}")

    # --- Load Data ---
    print("\nLoading data from LMDB...")
    model_zoo = LMDBDataset(args.lmdb_addr)
    adapters = []
    for cluster_id in range(len(model_zoo)):
        adapters.append(model_zoo[cluster_id].numpy())
    adapters = np.array(adapters)
    print("Data loaded successfully.")

    # --- Run the main function ---
    fitted_gmm, generated_samples, optimal_k = fit_and_sample_optimal_gmm(
        adapters,
        n_samples_to_generate=10000, # Generate 10k new model parameter vectors
        save_dir=exp_dir
    )

    # --- Save the best GMM model ---
    model_save_path = os.path.join(exp_dir, 'best_gmm_model.joblib')
    joblib.dump(fitted_gmm, model_save_path)
    print(f"\nBest GMM model saved to {model_save_path}")

    with lmdb.open(exp_dir, map_size=1024**4, readahead=False) as env:
        prepare(env, generated_samples, 16)

    print("\n--- Process Complete ---")
    print("You can now find the BIC plot and the trained GMM model in the experiment directory.")
    print("The generated samples are in the 'generated_samples' numpy array for you to save as needed.")
