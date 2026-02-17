import pandas as pd
import numpy as np
import time

# Custom Modules
import preprocessing as prep
import recommenders as rec
import evaluation as ev

def get_user_history_dict(data_list):   # Organizes user ratings for easy recall
    history = {}
    for u, i, r in data_list:
        if u not in history: history[u] = {}
        history[u][i] = r
    return history

def run():
    print("DS8001 Project: Recommender Analysis (5-Fold CV + Full Ranking)")

    # Load Data
    ratings, links, metadata_raw, keywords = prep.load_data()
    metadata_clean = prep.clean_metadata(metadata_raw, keywords, links)
    content_df = prep.get_content_data(metadata_clean, links)
    content_items_list = list(zip(content_df.index, content_df['soup']))
    all_movie_ids = set(ratings['movieId'].unique())
    
    # Setup Results Dictionary
    metrics_template = {"rmse": [], "mae": [], "prec": [], "rec": [], "f1": [], "map": [], "time": []}
    final_metrics = {
        "User-Based CF": {k: [] for k in metrics_template},
        "Item-Based CF": {k: [] for k in metrics_template},
        "Pure SVD":      {k: [] for k in metrics_template},
        "BellKor SVD":   {k: [] for k in metrics_template},
        "Content-Based": {k: [] for k in metrics_template}
    }

    n_folds = 5
    print(f"\nStarting {n_folds}-Fold Cross-Validation...")

    for fold, train_data, test_data in prep.get_kfold_data(ratings, n_splits=n_folds):
        print(f"\n=== FOLD {fold}/{n_folds} ===")
        
        # Helper Function to Record Results
        def record_metrics(algo_name, model, t_start, model_type='standard'):
            t_elap = time.time() - t_start
            
            # Accuracy
            rmse, mae = ev.calculate_rmse_mae(model, test_data)
            
            # Ranking - Full Eval
            if model_type == 'content': # Skip ranking for content-based in this loop for computational/time reasons -> Way too long....
                p, r, f1, map_k = 0, 0, 0, 0
            else:
                p, r, f1, map_k = ev.calculate_ranking_metrics(
                    model, train_data, test_data, all_movie_ids, k=10, model_type=model_type
                )
            
            # Save Info
            final_metrics[algo_name]["rmse"].append(rmse)
            final_metrics[algo_name]["mae"].append(mae)
            final_metrics[algo_name]["prec"].append(p)
            final_metrics[algo_name]["rec"].append(r)
            final_metrics[algo_name]["f1"].append(f1)
            final_metrics[algo_name]["map"].append(map_k)
            final_metrics[algo_name]["time"].append(t_elap)
            
            print(f"    {algo_name}: RMSE={rmse:.4f} | MAP@10={map_k:.4f}")

        # User-Based CF
        print("User-Based CF...")
        start = time.time()
        user_cf = rec.CollaborativeFiltering(mode='user', k=20)
        user_cf.fit(train_data)
        record_metrics("User-Based CF", user_cf, start)

        #  Item-Based CF
        print("Item-Based CF...")
        start = time.time()
        item_cf = rec.CollaborativeFiltering(mode='item', k=20)
        item_cf.fit(train_data)
        record_metrics("Item-Based CF", item_cf, start)

        # Pure SVD
        print("Pure SVD...")
        start = time.time()
        svd = rec.MatrixFactorizationSGD(n_factors=20, n_epochs=20, learning_rate=0.005, use_bias=False)
        svd.fit(train_data)
        record_metrics("Pure SVD", svd, start)

        # BellKor SVD
        print("BellKor SVD...")
        start = time.time()
        bellkor = rec.MatrixFactorizationSGD(n_factors=20, n_epochs=20, learning_rate=0.005, use_bias=True)
        bellkor.fit(train_data)
        record_metrics("BellKor SVD", bellkor, start)

        # Content-Based
        print("  5. Content-Based (Accuracy Only)...")
        start = time.time()
        cb = rec.ContentBased()
        cb.fit(content_items_list)
        
        # CB Specific Eval for Accuracy
        user_history = get_user_history_dict(train_data)
        sq_err, abs_err, count = 0, 0, 0
        for u, i, r in test_data:
            if u in user_history:
                pred = cb.predict_rating(user_history[u], i)
                sq_err += (r - pred)**2
                abs_err += abs(r - pred)
                count += 1
        
        rmse = np.sqrt(sq_err/count) if count > 0 else 0
        mae = abs_err/count if count > 0 else 0
        t_elap = time.time() - start
        
        # Fill dictionary (Rankings 0 for CB)
        final_metrics["Content-Based"]["rmse"].append(rmse)
        final_metrics["Content-Based"]["mae"].append(mae)
        for k in ["prec", "rec", "f1", "map"]: final_metrics["Content-Based"][k].append(0.0)
        final_metrics["Content-Based"]["time"].append(t_elap)
        print(f"    Content-Based: RMSE={rmse:.4f}")

    # Final Aggregation 
    print("\n" + "="*100)
    print(f"{'Algorithm':<15} | {'RMSE':<6} | {'MAE':<6} | {'F1@10':<6} | {'MAP':<6} | {'Time':<6}")
    print("-" * 100)
    
    summary = []
    for algo, m in final_metrics.items():   # Calc mean for every metric
        means = {k: np.mean(v) for k, v in m.items()}
        
        print(f"{algo:<15} | {means['rmse']:<6.3f} | {means['mae']:<6.3f} | {means['f1']:<6.3f} | {means['map']:<6.3f} | {means['time']:<6.1f}")
        
        summary.append([algo, means['rmse'], means['mae'], means['prec'], means['rec'], means['f1'], means['map'], means['time']])
        
    # Save to CSV
    cols = ["Algorithm", "RMSE", "MAE", "Precision", "Recall", "F1", "MAP", "Time"]
    pd.DataFrame(summary, columns=cols).to_csv("final_full_results.csv", index=False)
    print("\nFull Results saved to 'final_full_results.csv'")

    # DF creation with one row per FOLD per ALGO for plotting
    detailed_rows = []
    for algo, m in final_metrics.items():
        for i in range(n_folds):
            row = {
                "Algorithm": algo,
                "Fold": i + 1,
                "RMSE": m["rmse"][i],
                "MAE": m["mae"][i],
                "Precision": m["prec"][i],
                "Recall": m["rec"][i],
                "F1": m["f1"][i],
                "MAP": m["map"][i],
                "Time": m["time"][i]
            }
            detailed_rows.append(row)
            
    pd.DataFrame(detailed_rows).to_csv("detailed_fold_results.csv", index=False)
    print("Detailed Fold Results saved to 'detailed_fold_results.csv'")

if __name__ == "__main__":
    run()
