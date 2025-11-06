from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)  

new_df = pickle.load(open('movie_list.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))


print("Sample movies in dataset:")
print(new_df['title'].head(10).tolist())

@app.route('/')
def index():
    return "🎬 Movie Recommendation API is running."

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    movie = data.get('movie')

    if not movie:
        return jsonify({'error': 'Please provide a movie name in the "movie" field'}), 400

    movie = movie.strip()
    print(f"Received movie input: {movie}")

    
    matching_movies = new_df[new_df['title'].str.lower() == movie.lower()]
    
    if matching_movies.empty:
        return jsonify({'error': f'"{movie}" not found in database'}), 404

    movie_index = matching_movies.index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = [new_df.iloc[i[0]].title for i in movies_list]

    return jsonify({
        'movie': matching_movies.iloc[0].title,  
        'recommendations': recommended_movies
    })

if __name__ == '__main__':
    app.run(debug=True)
