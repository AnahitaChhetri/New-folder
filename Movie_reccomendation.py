import pandas as pd
from textblob import TextBlob

# Load data
def load_data(file_path='imdb_top_1000.csv'):
    df = pd.read_csv(file_path)
    df['combined_features'] = df['Genre'].fillna('') + ' ' + df['Overview'].fillna('')
    return df

movies_df = load_data()

# List all unique genres
def list_genres(df):
    return sorted(set(g.strip() for sub in df['Genre'].dropna().str.split(', ') for g in sub))

genres = list_genres(movies_df)

# Movie recommendation
def recommend_movies(genre=None, mood=None, rating=None, top_n=5):
    df = movies_df
    if genre:
        df = df[df['Genre'].str.contains(genre, case=False, na=False)]
    if rating:
        df = df[df['IMDB_Rating'] >= rating]
    results = []
    mood_polarity = TextBlob(mood).sentiment.polarity if mood else 0

    for _, row in df.iterrows():
        if pd.isna(row['Overview']):
            continue

        polarity = TextBlob(row['Overview']).sentiment.polarity

        # simple mood filter
        if mood and (mood_polarity < 0 and polarity > 0):
            continue

        results.append((row['Series_Title'], polarity))
        if len(results) == top_n:
            break

    return results

# Main program
def main():
    print("\n=== Movie Recommendation Assistant ===\n")
    name = input("Your name: ").strip()
    print(f"\nHi {name}!\n")
    # Show genres
    print("Available Genres:")
    for g in genres:
        print(" -", g)
    # Get inputs
    genre = input("\nEnter a genre: ").strip()
    mood = input("How do you feel today? ").strip()
    rating_input = input("Minimum IMDB rating or 'skip': ").strip().lower()
    rating = float(rating_input) if rating_input != "skip" else None

    # Get recommendations
    recs = recommend_movies(genre=genre, mood=mood, rating=rating)

    print("\n--- Recommendations ---")
    if not recs:
        print("No suitable movies found.")
    else:
        for i, (title, polarity) in enumerate(recs, 1):
            print(f"{i}. {title}  (Polarity: {polarity:.2f})")

    print("\nEnjoy your movie!")

if __name__ == "__main__":
    main()
