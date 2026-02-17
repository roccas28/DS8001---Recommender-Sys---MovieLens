import numpy as np
import math
from collections import Counter

class CollaborativeFiltering:   # Implements User-based and Item-based CF via Cosine Similarity.

    def __init__(self, mode='user', k=20):
        self.mode = mode  # 'user' or 'item'
        self.k = k
        self.matrix = None # The utility matrix
        self.sim_matrix = None
        self.user_index_map = {}
        self.item_index_map = {}
        
    def fit(self, train_data):  # train_data: list of tuples [(userId, movieId, rating)
        
        print(f"    Training Manual {self.mode.capitalize()}-Based CF...")
        
        # Map IDs to indices
        users = sorted(list(set(x[0] for x in train_data)))
        items = sorted(list(set(x[1] for x in train_data)))
        
        self.user_index_map = {u: i for i, u in enumerate(users)}
        self.item_index_map = {m: i for i, m in enumerate(items)}
        
        n_users = len(users)
        n_items = len(items)
        
        # Build Utility Matrix (Users x Items)
        self.matrix = np.zeros((n_users, n_items))  # Initialize with zeros
        for u, m, r in train_data:
            self.matrix[self.user_index_map[u], self.item_index_map[m]] = r
            
        # Compute Similarity Matrix
        if self.mode == 'user':
            data = self.matrix  # Similarity between Users (Rows)
        else:
            data = self.matrix.T    # Similarity between Items (Columns) -> Transpose so items are rows
            
        # Compute Cosine Similarity: Dot(A, B) / (Norm(A) * Norm(B))
        norms = np.linalg.norm(data, axis=1, keepdims=True) # Compute norms for every vector
        norms[norms == 0] = 1e-9 # Avoid div by zero
        
        # Normalize data
        normalized_data = data / norms
        
        # Compute Similarity (N x N)
        self.sim_matrix = np.dot(normalized_data, normalized_data.T)
        
        # Zero out diagonal (similarity to self)
        np.fill_diagonal(self.sim_matrix, 0)

    def predict(self, user_id, movie_id):   # Check if known
        if user_id not in self.user_index_map or movie_id not in self.item_index_map:
            return 3.0 # Fallback
            
        u_idx = self.user_index_map[user_id]
        m_idx = self.item_index_map[movie_id]
        
        if self.mode == 'user': # FIND SIMILAR USERS who rated this movie
            sim_scores = self.sim_matrix[u_idx]
            other_ratings = self.matrix[:, m_idx] # Column for this movie
        else:    # FIND SIMILAR ITEMS rated by this user
            sim_scores = self.sim_matrix[m_idx]
            other_ratings = self.matrix[u_idx, :]   # Row for this user

        # Filter: Only consider peers who rated the item AND have positive similarity
        indices = np.where((other_ratings > 0) & (sim_scores > 0))[0]
        
        if len(indices) == 0:
            return 3.0
            
        # Get Top K neighbors
        relevant_sims = sim_scores[indices]
        relevant_ratings = other_ratings[indices]
        
        # Sort by similarity desc
        if len(relevant_sims) > self.k:
            sorted_indices = np.argsort(relevant_sims)[::-1][:self.k]
            relevant_sims = relevant_sims[sorted_indices]
            relevant_ratings = relevant_ratings[sorted_indices]
        
        # Weighted Average
        if np.sum(relevant_sims) == 0:
            return 3.0
            
        prediction = np.dot(relevant_sims, relevant_ratings) / np.sum(relevant_sims)
        return prediction

class MatrixFactorizationSGD:   # Implements Matrix Factorization using Stochastic Gradient Descent.
    
    # use_bias=False: Pure SVD -> r = p . q
    # use_bias=True:  BellKor  -> r = mu + b_u + b_i + p . q
    
    def __init__(self, n_factors=20, n_epochs=20, learning_rate=0.005, reg=0.02, use_bias=True):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = learning_rate
        self.reg = reg
        self.use_bias = use_bias
        
        self.user_factors = None
        self.item_factors = None
        self.user_biases = None
        self.item_biases = None
        self.global_mean = 0
        
        self.user_map = {}
        self.item_map = {}

    def fit(self, train_data):  #  train_data: [(userId, movieId, rating)

        algo_name = "BellKor (Bias)" if self.use_bias else "Pure SVD"
        print(f"    Training {algo_name} (SGD)...")
        
        # Map IDs
        users = set(x[0] for x in train_data)
        items = set(x[1] for x in train_data)
        
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {i: j for j, i in enumerate(items)}
        
        n_users = len(users)
        n_items = len(items)
        
        # Initialize -> Factors: Random small numbers
        self.user_factors = np.random.normal(scale=0.1, size=(n_users, self.n_factors))
        self.item_factors = np.random.normal(scale=0.1, size=(n_items, self.n_factors))
        
        # Biases: Zeros
        self.user_biases = np.zeros(n_users)
        self.item_biases = np.zeros(n_items)
        self.global_mean = np.mean([x[2] for x in train_data])
        
        # SGD Loop
        for epoch in range(self.n_epochs):
            np.random.shuffle(train_data)   # Shuffle in place
            
            for u_raw, i_raw, r in train_data:
                u = self.user_map[u_raw]
                i = self.item_map[i_raw]
                
                dot_product = np.dot(self.user_factors[u], self.item_factors[i])     # Predict
                
                if self.use_bias:
                    prediction = self.global_mean + self.user_biases[u] + self.item_biases[i] + dot_product
                else:
                    prediction = dot_product
                
                error = r - prediction  # Error
                
                # Update & Save old values for simultaneous update
                u_vec = self.user_factors[u, :].copy()
                i_vec = self.item_factors[i, :].copy()
                
                # Update Latent Factors
                self.user_factors[u, :] += self.lr * (error * i_vec - self.reg * u_vec)
                self.item_factors[i, :] += self.lr * (error * u_vec - self.reg * i_vec)
                
                # Update Biases (if enabled)
                if self.use_bias:
                    self.user_biases[u] += self.lr * (error - self.reg * self.user_biases[u])
                    self.item_biases[i] += self.lr * (error - self.reg * self.item_biases[i])

    def predict(self, user_id, movie_id):
        if user_id not in self.user_map or movie_id not in self.item_map:
            return self.global_mean if self.use_bias else 2.5
        
        u = self.user_map[user_id]
        i = self.item_map[movie_id]
        
        dot_product = np.dot(self.user_factors[u], self.item_factors[i])
        
        if self.use_bias:
            prediction = self.global_mean + self.user_biases[u] + self.item_biases[i] + dot_product
        else:
            prediction = dot_product
            
        return np.clip(prediction, 0.5, 5.0)

class ContentBased: # TF-IDF Content-based Filtering

    def __init__(self):
        self.idf = {}
        self.tfidf_vectors = [] 
        self.norms = []
        self.movie_index_map = {}
        
    def fit(self, content_data):    #  content_data: List of tuples (movieId, text_soup)

        print("    Building Content-Based Model (TF-IDF)...")
        
        self.movie_index_map = {m: i for i, (m, _) in enumerate(content_data)}
        num_docs = len(content_data)
        doc_freqs = Counter()
        doc_term_counts = []
        
        # Tokenize
        for _, text in content_data:
            tokens = text.lower().split()
            counts = Counter(tokens)
            doc_term_counts.append(counts)
            for token in set(tokens):
                doc_freqs[token] += 1
                
        # IDF
        vocab = sorted(doc_freqs.keys())
        vocab_index = {word: i for i, word in enumerate(vocab)}
        
        for token, df in doc_freqs.items():
            self.idf[token] = math.log(num_docs / (df + 1))
            
        # TF-IDF Vectors (Sparse Dicts)
        for counts in doc_term_counts:
            vec = {}
            norm_sq = 0
            for token, count in counts.items():
                if token in self.idf:   # # Raw TF * IDF
                    score = count * self.idf[token]
                    idx = vocab_index[token]
                    vec[idx] = score
                    norm_sq += score ** 2
            self.tfidf_vectors.append(vec)
            self.norms.append(math.sqrt(norm_sq) if norm_sq > 0 else 1.0)

    def predict_rating(self, user_history, target_movie_id): #   Predicts rating based on similarity to user's history -> user_history: {movieId: rating}

        if target_movie_id not in self.movie_index_map:
            return 3.0
            
        target_idx = self.movie_index_map[target_movie_id]
        target_vec = self.tfidf_vectors[target_idx]
        target_norm = self.norms[target_idx]
        
        weighted_sum = 0
        total_weight = 0
        
        for hist_movie_id, rating in user_history.items():
            if hist_movie_id not in self.movie_index_map:
                continue
                
            hist_idx = self.movie_index_map[hist_movie_id]
            hist_vec = self.tfidf_vectors[hist_idx]
            hist_norm = self.norms[hist_idx]
            
            # Dot Product of sparse vectors
            dot = 0
            if len(target_vec) < len(hist_vec):
                for k, v in target_vec.items():
                    if k in hist_vec: dot += v * hist_vec[k]
            else:
                for k, v in hist_vec.items():
                    if k in target_vec: dot += v * target_vec[k]
                        
            sim = dot / (target_norm * hist_norm)
            
            if sim > 0:
                weighted_sum += sim * rating
                total_weight += sim
                
        if total_weight == 0:
            return 3.0
            
        return weighted_sum / total_weight
