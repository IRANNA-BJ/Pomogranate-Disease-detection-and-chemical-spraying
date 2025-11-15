#!/usr/bin/env python3
"""
Mobile Web Interface for Fruit Disease Detection
===============================================

Flask web application for mobile image upload and analysis.
Allows users to upload images from mobile phones via web browser.

Author: AI Assistant
Date: 2025-10-25
"""

import os
import time
import json
from pathlib import Path
from flask import Flask, request, render_template_string, jsonify, send_from_directory
import numpy as np
from PIL import Image
import base64
from io import BytesIO

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow as tf
    tflite = tf.lite


class MobileWebInference:
    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.class_names = ['Anthracnose', 'Healthy']
        
        # Load model
        self.interpreter = tflite.Interpreter(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = self.input_details[0]['shape']
        self.img_height = self.input_shape[1]
        self.img_width = self.input_shape[2]
    
    def predict_image(self, image):
        # Preprocess
        image = image.convert('RGB').resize((self.img_width, self.img_height))
        image_array = np.array(image, dtype=np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
        
        # Inference
        self.interpreter.set_tensor(self.input_details[0]['index'], image_array)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        confidence = float(output_data[0][0])
        predicted_class_idx = 1 if confidence > 0.5 else 0
        predicted_class = self.class_names[predicted_class_idx]
        display_confidence = confidence if predicted_class_idx == 1 else (1 - confidence)
        
        return {
            'predicted_class': predicted_class,
            'confidence': display_confidence,
            'is_confident': display_confidence >= 0.5
        }


# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# HTML template for mobile interface
MOBILE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🍎 Fruit Disease Detection</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f0f8f0; }
        .container { max-width: 600px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #2e7d32; margin-bottom: 30px; }
        .upload-area { border: 3px dashed #4caf50; padding: 40px; text-align: center; border-radius: 10px; margin: 20px 0; background: #f9fff9; }
        .upload-area.dragover { background: #e8f5e8; border-color: #2e7d32; }
        input[type="file"] { display: none; }
        .upload-btn { background: #4caf50; color: white; padding: 15px 30px; border: none; border-radius: 5px; font-size: 16px; cursor: pointer; }
        .upload-btn:hover { background: #45a049; }
        .camera-btn { background: #2196f3; color: white; padding: 15px 30px; border: none; border-radius: 5px; font-size: 16px; cursor: pointer; margin: 10px; }
        .preview { max-width: 100%; margin: 20px 0; border-radius: 10px; }
        .result { margin: 20px 0; padding: 20px; border-radius: 10px; text-align: center; font-size: 18px; }
        .healthy { background: #e8f5e8; color: #2e7d32; border: 2px solid #4caf50; }
        .disease { background: #ffebee; color: #c62828; border: 2px solid #f44336; }
        .loading { text-align: center; margin: 20px 0; }
        .spinner { border: 4px solid #f3f3f3; border-top: 4px solid #4caf50; border-radius: 50%; width: 40px; height: 40px; animation: spin 1s linear infinite; margin: 0 auto; }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .instructions { background: #e3f2fd; padding: 15px; border-radius: 5px; margin: 20px 0; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🍎 Fruit Disease Detection</h1>
        
        <div class="instructions">
            <h3>📱 How to use:</h3>
            <ul>
                <li>Take a clear photo of the fruit</li>
                <li>Ensure good lighting</li>
                <li>Focus on diseased areas if visible</li>
                <li>Upload or capture image below</li>
            </ul>
        </div>
        
        <div class="upload-area" id="uploadArea">
            <p>📸 Drag & drop image here or click to select</p>
            <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                📁 Select Image
            </button>
            <button class="camera-btn" onclick="document.getElementById('cameraInput').click()">
                📷 Take Photo
            </button>
            <input type="file" id="fileInput" accept="image/*">
            <input type="file" id="cameraInput" accept="image/*" capture="environment">
        </div>
        
        <div id="preview"></div>
        <div id="loading" class="loading" style="display: none;">
            <div class="spinner"></div>
            <p>🔍 Analyzing image...</p>
        </div>
        <div id="result"></div>
    </div>

    <script>
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const cameraInput = document.getElementById('cameraInput');
        const preview = document.getElementById('preview');
        const loading = document.getElementById('loading');
        const result = document.getElementById('result');

        // Drag and drop handlers
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });

        // File input handlers
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        cameraInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });

        function handleFile(file) {
            if (!file.type.startsWith('image/')) {
                alert('Please select an image file');
                return;
            }

            // Show preview
            const reader = new FileReader();
            reader.onload = (e) => {
                preview.innerHTML = `<img src="${e.target.result}" class="preview" alt="Preview">`;
            };
            reader.readAsDataURL(file);

            // Upload and analyze
            uploadAndAnalyze(file);
        }

        function uploadAndAnalyze(file) {
            loading.style.display = 'block';
            result.innerHTML = '';

            const formData = new FormData();
            formData.append('image', file);

            fetch('/analyze', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                loading.style.display = 'none';
                displayResult(data);
            })
            .catch(error => {
                loading.style.display = 'none';
                result.innerHTML = `<div class="result disease">❌ Error: ${error.message}</div>`;
            });
        }

        function displayResult(data) {
            if (data.error) {
                result.innerHTML = `<div class="result disease">❌ Error: ${data.error}</div>`;
                return;
            }

            const isHealthy = data.predicted_class === 'Healthy';
            const emoji = isHealthy ? '🍎' : '🦠';
            const className = isHealthy ? 'healthy' : 'disease';
            const confidence = (data.confidence * 100).toFixed(1);
            
            result.innerHTML = `
                <div class="result ${className}">
                    <h2>${emoji} ${data.predicted_class}</h2>
                    <p>Confidence: ${confidence}%</p>
                    ${data.is_confident ? '' : '<p>⚠️ Low confidence - try better lighting</p>'}
                </div>
            `;
        }
    </script>
</body>
</html>
"""

# Global inference engine
inference_engine = None

@app.route('/')
def index():
    return render_template_string(MOBILE_HTML)

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'})
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'})
        
        # Load and process image
        image = Image.open(file.stream)
        result = inference_engine.predict_image(image)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)})

def run_web_interface(model_path: str, host: str = '0.0.0.0', port: int = 5000):
    global inference_engine
    inference_engine = MobileWebInference(model_path)
    
    print(f"🌐 Starting mobile web interface...")
    print(f"📱 Access from mobile: http://YOUR_COMPUTER_IP:{port}")
    print(f"💻 Access locally: http://localhost:{port}")
    
    app.run(host=host, port=port, debug=False)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python mobile_web_interface.py <model_path>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    run_web_interface(model_path)
