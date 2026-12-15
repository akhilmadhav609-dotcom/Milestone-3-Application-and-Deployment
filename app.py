from pathlib import Path
from flask import Flask, render_template, request, jsonify
from inference import Predictor, InputError

ROOT = Path(__file__).resolve().parent

# Initialise the application and model once.
def create_app(artifact_dir=ROOT/'artifacts'):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 32*1024*1024
    predictor = Predictor(artifact_dir)

    @app.get('/')
    def index():
        return render_template('index.html', result=None, error=None)

    # Process browser uploads and return predictions.
    @app.post('/predict')
    @app.post('/api/predict')
    def predict():
        try:
            file = request.files.get('file')
            if file is None:
                raise InputError('Please choose a file.')
            result = predictor.predict(file.filename, file.read())
        except InputError as exc:
            if request.path.startswith('/api/'):
                return jsonify(error=str(exc)), 400
            return render_template('index.html', result=None, error=str(exc)), 400
        if request.path.startswith('/api/'):
            return jsonify(result)
        return render_template('index.html', result=result, error=None)

    # Handle uploads larger than the configured limit.
    @app.errorhandler(413)
    def too_large(_):
        error = 'File exceeds the 32 MB upload limit.'
        if request.path.startswith('/api/'):
            return jsonify(error=error), 413
        return render_template('index.html', result=None, error=error), 413
    return app

if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000, debug=False)
