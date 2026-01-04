from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

@app.route('/')
def index_v1():
    return render_template('versi1.html')

@app.route('/v2')
def index_v2():
    return render_template('versi2.html')

@app.route('/hitung_similarity', methods=['POST'])
def hitung():
    try:
        data = request.get_json()
        text1 = data.get('sinopsis1', '')
        text2 = data.get('sinopsis2', '')

        if not text1 or not text2:
            return jsonify({'status': 'error', 'message': 'Kedua sinopsis harus diisi!'})

        documents = [text1, text2]
        tfidf = TfidfVectorizer().fit_transform(documents)
        pairwise_similarity = cosine_similarity(tfidf[0:1], tfidf)
        
        skor = pairwise_similarity[0][1]
        persentase = round(skor * 100, 2)
        
        return jsonify({
            'status': 'success', 
            'score': persentase,
            'message': f"Tingkat Kemiripan: {persentase}%"
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True)