import numpy as np
import math
from collections import defaultdict

def calculate_rmse_mae(model, test_data, model_name="Model"):   # Calc RMSE & MAE

    squared_error = 0
    abs_error = 0
    count = 0
    
    for u, i, r_true in test_data:
        try:
            if hasattr(model, 'predict_rating'):    # Content-based handles predictions differently 
                r_pred = 3.0 
            else:
                r_pred = model.predict(u, i)
        except:
            r_pred = 3.0
            
        error = r_true - r_pred
        squared_error += error ** 2
        abs_error += abs(error)
        count += 1
        
    if count == 0:
        return 0.0, 0.0
        
    rmse = math.sqrt(squared_error / count)
    mae = abs_error / count
    
    return rmse, mae

def calculate_ap_at_k(recommended_items, relevant_items_set, k=10): # Calc Average Precision (AP) @ k.

    hits = 0
    sum_precisions = 0
    
    for i, movie_id in enumerate(recommended_items[:k]):
        if movie_id in relevant_items_set:
            hits += 1
            precision_at_i = hits / (i + 1)
            sum_precisions += precision_at_i
            
    if not relevant_items_set:
        return 0.0
        
    return sum_precisions / min(len(relevant_items_set), k)

def calculate_ranking_metrics(model, train_data, test_data, all_movie_ids, k=10, model_type='standard'):    #   Calculates Precision, Recall, F1, and MAP @ k for ALL users in test_data -> Returns: (Precision, Recall, F1, MAP)

    print(f"    -> Evaluating Ranking (Top-{k}) on ALL test users...")
    
    # Organize Test Data
    user_test_ratings = defaultdict(dict)
    user_test_relevant = defaultdict(set)
    
    for u, i, r in test_data:
        user_test_ratings[u][i] = r
        if r >= 4.0: # Threshold for "Relevant"
            user_test_relevant[u].add(i)
            
    # Organize Train Data -> exclude seen items
    user_train_items = defaultdict(set)
    for u, i, r in train_data:
        user_train_items[u].add(i)
        
    precisions, recalls, f1s, aps = [], [], [], []
    
    target_users = list(user_test_ratings.keys())    # Iterate over ALL users in test set
    
    for user_id in target_users:
        relevant_items = user_test_relevant[user_id]
        
        if not relevant_items:  # Skip users who have no "liked" items in the test set (can't calc Recall/MAP)
            continue
            
        seen_items = user_train_items[user_id]
        predictions = []
        
        candidate_items = list(all_movie_ids)   # Predict on all candidate items
        
        for movie_id in candidate_items:
            if movie_id in seen_items:
                continue
                
            if model_type == 'content':
                pred = 0 
            else:
                pred = model.predict(user_id, movie_id)
            
            predictions.append((movie_id, pred))
            
        predictions.sort(key=lambda x: x[1], reverse=True)  # Sort desc by predicted rating
        top_k = [p[0] for p in predictions[:k]]

        
        # Binary Metrics (Hit/Miss)
        hits = sum(1 for item in top_k if item in relevant_items)
        prec = hits / k
        rec = hits / len(relevant_items)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        
        # Rank-Aware Metric
        ap = calculate_ap_at_k(top_k, relevant_items, k)
        
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        aps.append(ap)
        
    return (np.mean(precisions), np.mean(recalls), np.mean(f1s), np.mean(aps))
