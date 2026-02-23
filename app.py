from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
from classify import classify
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Serve the HTML file
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/classify', methods=['POST'])
def classify_logs():
    try:
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.lower().endswith('.csv'):
            return jsonify({'error': 'File must be a CSV'}), 400
        
        # Read CSV directly from uploaded file
        try:
            df = pd.read_csv(file.stream)
        except Exception as e:
            return jsonify({'error': f'Error reading CSV: {str(e)}'}), 400
        
        # Validate required columns
        required_columns = {'source', 'log_message'}
        if not required_columns.issubset(df.columns):
            return jsonify({'error': f'CSV must contain columns: {", ".join(required_columns)}'}), 400
        
        # Perform classification
        try:
            logs_data = list(zip(df["source"], df["log_message"]))
            labels = classify(logs_data)
            
            # Create results
            results = []
            for i, (source, log_message) in enumerate(logs_data):
                results.append({
                    'source': source,
                    'log_message': log_message,
                    'predicted_label': labels[i]
                })
            
            return jsonify(results)
            
        except Exception as e:
            return jsonify({'error': f'Classification error: {str(e)}'}), 500
        
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)