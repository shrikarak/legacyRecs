import pytest
import pandas as pd
from legacy_recs.recommender import Recommender

@pytest.fixture
def sample_data():
    """Provides a sample ratings DataFrame for testing."""
    data = {
        'user_id': [1, 1, 2, 2, 3, 3, 4, 4, 4],
        'item_id': [101, 102, 101, 103, 102, 104, 103, 104, 105],
        'rating':  [5, 4, 4, 5, 5, 3, 2, 2, 5]
    }
    return pd.DataFrame(data)

def test_recommender_initialization(sample_data):
    """Tests if the Recommender class initializes correctly."""
    recommender = Recommender(sample_data)
    assert recommender is not None
    assert not recommender.user_item_matrix.empty
    assert not recommender.user_similarity_matrix.empty
    assert 101 in recommender.user_item_matrix.columns
    assert 1 in recommender.user_item_matrix.index

def test_recommender_initialization_fails_with_bad_data():
    """Tests that initialization fails if columns are missing."""
    bad_data = pd.DataFrame({'user': [1], 'item': [101], 'score': [5]})
    with pytest.raises(ValueError):
        Recommender(bad_data)

def test_get_recommendations_for_user(sample_data):
    """
    Tests the recommendation logic for a specific user.

    Based on cosine similarity, User 3 is the most similar neighbor to User 1.
    This is because of their ratings on item 102 (user 1 gave a 4, user 3 a 5).
    User 3 also rated item 104 (rating 3), which User 1 has not rated.
    Therefore, item 104 should be the top recommendation for User 1 when considering
    only the single nearest neighbor.
    """
    recommender = Recommender(sample_data)
    recommendations = recommender.get_recommendations(user_id=1, k_neighbors=1, n_recommendations=5)
    
    assert not recommendations.empty
    # Check that the top recommendation is the expected one
    top_recommendation_item_id = recommendations['item_id'].iloc[0]
    assert top_recommendation_item_id == 104

def test_get_recommendations_filters_rated_items(sample_data):
    """
    Tests that the recommender does not suggest items the user has already rated.
    """
    recommender = Recommender(sample_data)
    recommendations = recommender.get_recommendations(user_id=1, k_neighbors=2, n_recommendations=5)
    
    user_1_rated_items = sample_data[sample_data['user_id'] == 1]['item_id'].tolist()
    
    for item_id in recommendations['item_id']:
        assert item_id not in user_1_rated_items

def test_get_recommendations_for_nonexistent_user(sample_data):
    """
    Tests that an empty DataFrame is returned for a user not in the dataset.
    """
    recommender = Recommender(sample_data)
    recommendations = recommender.get_recommendations(user_id=999)
    assert recommendations.empty

def test_recommendations_are_sorted_by_score(sample_data):
    """
    Tests that the output recommendations are sorted by predicted_score in descending order.
    """
    recommender = Recommender(sample_data)
    recommendations = recommender.get_recommendations(user_id=1, k_neighbors=3, n_recommendations=5)
    
    if not recommendations.empty:
        scores = recommendations['predicted_score'].tolist()
        assert scores == sorted(scores, reverse=True)
