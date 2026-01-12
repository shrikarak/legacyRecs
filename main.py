import argparse
import pandas as pd
from legacy_recs.recommender import Recommender

def main():
    """
    Main function to run the recommendation engine from the command line.
    """
    parser = argparse.ArgumentParser(
        description="Generate recommendations based on user ratings using a collaborative filtering algorithm."
    )
    parser.add_argument(
        '--datafile',
        type=str,
        required=True,
        help="Path to the CSV file containing the ratings data. Must have 'user_id', 'item_id', and 'rating' columns."
    )
    parser.add_argument(
        '--user_id',
        type=int,
        required=True,
        help="The user ID to generate recommendations for."
    )
    parser.add_argument(
        '--k_neighbors',
        type=int,
        default=10,
        help="The number of similar users (neighbors) to consider for recommendations. Default is 10."
    )
    parser.add_argument(
        '--n_recommendations',
        type=int,
        default=5,
        help="The number of top recommendations to return. Default is 5."
    )

    args = parser.parse_args()

    try:
        print(f"Loading ratings data from {args.datafile}...")
        ratings_df = pd.read_csv(args.datafile)
    except FileNotFoundError:
        print(f"Error: Data file not found at {args.datafile}")
        return
    except Exception as e:
        print(f"Error loading data file: {e}")
        return

    try:
        print("Initializing recommendation engine...")
        recommender = Recommender(ratings_df)
        
        print(f"Generating {args.n_recommendations} recommendations for user {args.user_id} based on {args.k_neighbors} neighbors...")
        recommendations = recommender.get_recommendations(
            user_id=args.user_id,
            k_neighbors=args.k_neighbors,
            n_recommendations=args.n_recommendations
        )

        if recommendations.empty:
            print("\nCould not generate recommendations. The user may not exist in the dataset or has no similar neighbors.")
        else:
            print(f"\nTop {len(recommendations)} Recommendations for User {args.user_id}:")
            print(recommendations.to_string(index=False))

    except ValueError as e:
        print(f"Error during recommendation: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
