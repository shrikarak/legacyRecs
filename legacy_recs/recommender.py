import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class Recommender:
    """
    A simple user-based collaborative filtering recommendation engine.

    This class implements the core logic of a recommendation system based on
    finding similar users and recommending items they have rated highly.
    The methodology is inspired by foundational collaborative filtering patents.
    """

    def __init__(self, ratings_df: pd.DataFrame):
        """
        Initializes the Recommender.

        Args:
            ratings_df: A pandas DataFrame with columns ['user_id', 'item_id', 'rating'].
        """
        if not all(col in ratings_df.columns for col in ['user_id', 'item_id', 'rating']):
            raise ValueError("Input DataFrame must contain 'user_id', 'item_id', and 'rating' columns.")
        
        self.ratings_df = ratings_df
        self.user_item_matrix = self._create_user_item_matrix()
        self.user_similarity_matrix = self._calculate_similarity()

    def _create_user_item_matrix(self) -> pd.DataFrame:
        """
        Creates a user-item matrix from the ratings DataFrame.

        Rows represent users, columns represent items, and cells contain ratings.
        Missing values (where a user has not rated an item) are filled with 0.
        
        Returns:
            A pandas DataFrame representing the user-item matrix.
        """
        matrix = self.ratings_df.pivot_table(
            index='user_id',
            columns='item_id',
            values='rating'
        ).fillna(0)
        return matrix

    def _calculate_similarity(self) -> pd.DataFrame:
        """
        Calculates the cosine similarity between users.

        Returns:
            A pandas DataFrame representing the user-user similarity matrix.
        """
        similarity_matrix = cosine_similarity(self.user_item_matrix)
        user_similarity_df = pd.DataFrame(
            similarity_matrix,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        return user_similarity_df

    def get_recommendations(self, user_id: int, k_neighbors: int = 5, n_recommendations: int = 5) -> pd.DataFrame:
        """
        Generates item recommendations for a given user.

        The method finds the 'k' most similar users (neighbors) and identifies
        items they have rated highly that the target user has not yet rated.

        Args:
            user_id: The ID of the user to generate recommendations for.
            k_neighbors: The number of similar users to consider.
            n_recommendations: The number of items to recommend.

        Returns:
            A pandas DataFrame with the top 'n' recommended items and their
            predicted scores, or an empty DataFrame if no recommendations can be made.
        """
        if user_id not in self.user_similarity_matrix.index:
            return pd.DataFrame(columns=['item_id', 'predicted_score'])

        # Get the similarity scores for the target user and remove the user themselves
        similar_users = self.user_similarity_matrix[user_id].drop(user_id).sort_values(ascending=False)
        
        # Select the top k neighbors
        neighbors = similar_users.head(k_neighbors)

        if neighbors.empty:
            return pd.DataFrame(columns=['item_id', 'predicted_score'])

        # Get the items rated by the neighbors
        neighbor_ratings = self.user_item_matrix.loc[neighbors.index]

        # Calculate the predicted score for each item
        # The score is the sum of the similarity-weighted ratings from neighbors
        predicted_scores = neighbor_ratings.apply(lambda col: sum(col * neighbors) / sum(neighbors), axis=0)

        # Get the items the target user has already rated
        user_rated_items = self.user_item_matrix.loc[user_id]
        rated_item_ids = user_rated_items[user_rated_items > 0].index

        # Filter out items the user has already rated and sort by score
        recommendations = predicted_scores.drop(rated_item_ids, errors='ignore').sort_values(ascending=False)

        # Format the output
        recommendations_df = recommendations.head(n_recommendations).reset_index()
        recommendations_df.columns = ['item_id', 'predicted_score']
        
        return recommendations_df
