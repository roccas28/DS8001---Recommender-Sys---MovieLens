import pandas as pd
import numpy as np
from ast import literal_eval
from sklearn.model_selection import KFold

DATA_PATH = './data/'   # Defining path

def load_data():
    print("Loading data...")
    ratings = pd.read_csv(f'{DATA_PATH}ratings_small.csv')
    links = pd.read_csv(f'{DATA_PATH}links_small.csv')
    links = links[links['tmdbId'].notnull()]['tmdbId'].astype('int')
    metadata = pd.read_csv(f'{DATA_PATH}movies_metadata.csv', low_memory=False)
    keywords = pd.read_csv(f'{DATA_PATH}keywords.csv')
    return ratings, links, metadata, keywords

def clean_metadata(metadata, keywords, links):
    print("Cleaning metadata...")
    metadata = metadata.drop([19730, 29503, 35587]) # Dropping trouble makers....
    metadata['id'] = pd.to_numeric(metadata['id'], errors='coerce')
    metadata.dropna(subset=['id'], inplace=True)
    metadata['id'] = metadata['id'].astype('int')
    
    valid_tmdb_ids = links.values   # Verifying IDs
    metadata = metadata[metadata['id'].isin(valid_tmdb_ids)]
    
    keywords['id'] = keywords['id'].astype('int')
    metadata = metadata.merge(keywords, on='id', how='left')    # Merge keywords into one file
    
    features = ['genres', 'keywords']
    for feature in features:
        metadata[feature] = metadata[feature].apply(literal_eval)   # Convert into lists
        metadata[feature] = metadata[feature].apply(lambda x: [i['name'] for i in x] if isinstance(x, list) else [])    # Keep only genre for Content
    
    metadata['tagline'] = metadata['tagline'].fillna('')
    metadata['overview'] = metadata['overview'].fillna('')
    
    def create_soup(x): # Combines the 3 below to process together.
        return x['overview'] + ' ' + x['tagline'] + ' ' + ' '.join(x['keywords'])
    
    metadata['soup'] = metadata.apply(create_soup, axis=1)
    return metadata

def get_content_data(metadata, links):  # Data R for Content-Based
    links_df = pd.read_csv(f'{DATA_PATH}links_small.csv')
    links_df = links_df[links_df['tmdbId'].notnull()]
    links_df['tmdbId'] = links_df['tmdbId'].astype('int')
    
    content_df = metadata.merge(links_df, left_on='id', right_on='tmdbId')
    content_df = content_df.set_index('movieId')
    return content_df[['title', 'soup', 'genres']]

def get_kfold_data(ratings, n_splits=5):    # Generator that yields (train_data, test_data) tuples for K-Fold CV -> Returns lists of tuples: userId, movieId, rating

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)    # Tuples for K-Fold CV
    
    data_array = ratings[['userId', 'movieId', 'rating']].to_numpy()    # DF -> Array
    
    fold = 1
    for train_idx, test_idx in kf.split(data_array):
        print(f"  Preparing Fold {fold}/{n_splits}...")
        
        # Split data
        train_np = data_array[train_idx]
        test_np = data_array[test_idx]
        
        # Convert back to list of tuples
        train_data = list(map(tuple, train_np))
        test_data = list(map(tuple, test_np))
        
        yield fold, train_data, test_data
        fold += 1
