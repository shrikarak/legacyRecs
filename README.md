# LegacyRecs: A Classic Recommendation Engine

`LegacyRecs` is a simple, lightweight, and transparent recommendation engine library and command-line tool written in Python. It is based on the foundational concepts of user-based collaborative filtering, as described in early, now-expired software patents for recommendation systems (such as U.S. Patent No. 6,985,922).

This project was created to provide a clear and understandable implementation of a classic recommendation algorithm, serving as:
*   An **educational tool** for understanding the fundamentals of collaborative filtering.
*   A **baseline model** for data scientists to compare against more complex algorithms.
*   A **simple recommendation feature** for small-scale projects without the need for large, black-box machine learning services.

## Features

*   **User-Based Collaborative Filtering:** Generates recommendations by finding users with similar tastes.
*   **Tunable Parameters:** Control the number of "neighbors" (`k`) and the number of recommendations to generate.
*   **Library and CLI:** Use `LegacyRecs` as a command-line tool for quick recommendations or import it as a library into your own Python projects.
*   **Simple Data Format:** Works with a straightforward CSV file containing user IDs, item IDs, and ratings.

## Project Structure
```
legacyRecs/
├── legacy_recs/
│   ├── __init__.py
│   └── recommender.py      # Core Recommender class
├── tests/
│   └── test_recommender.py # Unit tests
├── data/
│   └── sample_ratings.csv  # Sample dataset
├── main.py                 # Command-line interface (CLI)
├── README.md
└── requirements.txt
```

## Installation

1.  Clone this repository:
    ```bash
    git clone https://github.com/shrikarak/legacyRecs.git
    cd legacyRecs
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage Guide

`LegacyRecs` can be used as both a command-line tool and a Python library.

### 1. Command-Line Interface (CLI) Usage

The `main.py` script provides an easy way to generate recommendations directly from your terminal.

**Syntax:**
```bash
python main.py --datafile <path_to_csv> --user_id <user_id> [options]
```

**Arguments:**
*   `--datafile`: (Required) Path to the CSV ratings file.
*   `--user_id`: (Required) The ID of the user to get recommendations for.
*   `--k_neighbors`: (Optional) The number of similar users to consider. Defaults to `10`.
*   `--n_recommendations`: (Optional) The number of recommendations to return. Defaults to `5`.

**Example:**
Using the included sample data to get 5 recommendations for User 1:
```bash
python main.py --datafile data/sample_ratings.csv --user_id 1
```

**Expected Output:**
```
Loading ratings data from data/sample_ratings.csv...
Initializing recommendation engine...
Generating 5 recommendations for user 1 based on 10 neighbors...

Top 5 Recommendations for User 1:
 item_id  predicted_score
     105         1.936492
     104         1.383208
```

### 2. Library Usage

You can import the `Recommender` class into your own Python scripts for more flexible integration.

**Example:**
```python
import pandas as pd
from legacy_recs.recommender import Recommender

# 1. Load your ratings data into a pandas DataFrame
# The DataFrame must have 'user_id', 'item_id', and 'rating' columns
try:
    ratings_df = pd.read_csv('data/sample_ratings.csv')
except FileNotFoundError:
    print("Data file not found.")
    exit()

# 2. Initialize the Recommender with your data
try:
    recommender = Recommender(ratings_df)

    # 3. Get recommendations for a specific user
    user_id_to_recommend = 1
    recommendations = recommender.get_recommendations(
        user_id=user_id_to_recommend,
        k_neighbors=5,
        n_recommendations=3
    )

    if recommendations.empty:
        print(f"Could not generate recommendations for user {user_id_to_recommend}.")
    else:
        print(f"Top recommendations for User {user_id_to_recommend}:")
        print(recommendations)

except ValueError as e:
    print(f"Error: {e}")

```

## Data Format

The input data must be a CSV file with the following three columns:
*   `user_id`: A unique identifier for each user.
*   `item_id`: A unique identifier for each item.
*   `rating`: The numerical rating given by the user to the item.

Example (`data/sample_ratings.csv`):
```csv
user_id,item_id,rating
1,101,5
1,102,4
1,103,1
2,101,4
...
```
