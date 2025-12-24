"""
Fruit Freshness Classification - Flask Web Application
Kelompok 10 - Visi Komputer

This application allows users to upload fruit images and get
classification results (Fresh/Rotten) with disease detection visualization.
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import cv2
import numpy as np
from pathlib import Path
import os
import base64
from io import BytesIO
from PIL import Image
import warnings
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.color import rgb2lab
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
import pickle
import json

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ============================================================
# IMAGE PROCESSING FUNCTIONS
# ============================================================

def remove_bg(img_rgb):
    """Remove background using S-channel"""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1]
    _, mask = cv2.threshold(s, 70, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.bitwise_and(img_rgb, img_rgb, mask=mask), mask, hsv

def segment_disease(img_rgb, bg_mask, hsv_cached):
    """Detect rotten/disease areas on fruit"""
    h, s, v = hsv_cached[:, :, 0], hsv_cached[:, :, 1], hsv_cached[:, :, 2]
    
    if np.sum(bg_mask > 0) < 100:
        return np.zeros_like(h, dtype=np.uint8)
    
    fruit_pixels_v = v[bg_mask > 0]
    fruit_pixels_s = s[bg_mask > 0]
    
    v_mean, v_std = np.mean(fruit_pixels_v), np.std(fruit_pixels_v)
    s_mean, s_std = np.mean(fruit_pixels_s), np.std(fruit_pixels_s)
    
    dark_threshold = max(v_mean - 1.5 * v_std, 30)
    dark_mask = (v < dark_threshold) & (bg_mask > 0)
    brown_hue_mask = ((h < 20) | (h > 160)) & (v < v_mean) & (bg_mask > 0)
    low_sat_threshold = max(s_mean - 2 * s_std, 20)
    grayish_mask = (s < low_sat_threshold) & (v < v_mean + v_std) & (bg_mask > 0)
    very_dark_mask = (v < 50) & (bg_mask > 0)
    
    combined_mask = dark_mask | brown_hue_mask | grayish_mask | very_dark_mask
    
    disease_mask = np.zeros_like(h, dtype=np.uint8)
    disease_mask[combined_mask] = 255
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, kernel)
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, kernel)
    
    return disease_mask

# ============================================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================================

def calc_shade_prom(glcm):
    shade_list, prom_list = [], []
    for i in range(glcm.shape[3]):
        P = glcm[:, :, 0, i]
        P = P / (np.sum(P) + 1e-10)
        rows, cols = P.shape
        r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
        ux, uy = np.sum(r * P), np.sum(c * P)
        term = r + c - ux - uy
        shade_list.append(np.sum((term ** 3) * P))
        prom_list.append(np.sum((term ** 4) * P))
    return np.mean(shade_list), np.mean(prom_list)

def extract_glcm_features_fast(channel, levels=64):
    if channel.size == 0 or channel.shape[0] <= 1 or channel.shape[1] <= 1:
        return [0] * 16
    if channel.max() > 0:
        channel = (channel.astype(float) / channel.max() * (levels - 1)).astype(np.uint8)
    else:
        channel = channel.astype(np.uint8)
    glcm = graycomatrix(channel, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=levels, symmetric=True, normed=True)
    features = []
    for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
        vals = graycoprops(glcm, prop).flatten()
        features.extend(vals)
    return features

def extract_roi_once(img_rgb, mask):
    x, y, w, h = cv2.boundingRect(mask)
    mask_bool = mask > 0
    roi_rgb = img_rgb[y:y+h, x:x+w] if w > 1 and h > 1 else img_rgb
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = rgb2lab(img_rgb)
    return {
        'roi_rgb': roi_rgb, 'gray': gray,
        'gray_roi': gray[y:y+h, x:x+w] if w > 1 and h > 1 else gray,
        'hsv': hsv, 'hsv_roi': hsv[y:y+h, x:x+w] if w > 1 and h > 1 else hsv,
        'lab': lab, 'mask_bool': mask_bool, 'bbox': (x, y, w, h)
    }

def extract_color_features(img_rgb, mask, data):
    features = []
    mean_rgb, std_rgb = cv2.meanStdDev(img_rgb, mask=mask)
    features.extend(mean_rgb.flatten())
    mean_hsv, _ = cv2.meanStdDev(data['hsv'], mask=mask)
    features.extend(mean_hsv.flatten())
    if np.any(data['mask_bool']):
        features.extend([np.mean(data['lab'][:,:,i][data['mask_bool']]) for i in range(3)])
    else:
        features.extend([0, 0, 0])
    features.extend(std_rgb.flatten())
    if np.any(data['mask_bool']):
        pixels = data['gray'][data['mask_bool']]
        features.extend([kurtosis(pixels), skew(pixels)])
    else:
        features.extend([0, 0])
    return features

def extract_shape_features(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = np.sum(mask > 0)
    num_spots = len(contours)
    if num_spots > 0:
        areas = [cv2.contourArea(c) for c in contours]
        return [area, num_spots, min(areas), max(areas)]
    return [area, 0, 0, 0]

def extract_texture_model1(data):
    """Model 1: 70 texture features (22 gray + 48 HSV)"""
    try:
        features = []
        x, y, w, h = data['bbox']
        if w <= 1 or h <= 1: return [0] * 70
        gray_roi = data['gray_roi']
        if gray_roi is None or gray_roi.size == 0: return [0] * 70
        if gray_roi.max() > 0:
            gray_roi = (gray_roi.astype(float) / gray_roi.max() * 63).astype(np.uint8)
        glcm_gray = graycomatrix(gray_roi, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                 levels=64, symmetric=True, normed=True)
        mean_props = []
        for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
            vals = graycoprops(glcm_gray, prop).flatten()
            features.extend(vals)
            mean_props.append(np.mean(vals))
        features.extend(mean_props)
        shade, prom = calc_shade_prom(glcm_gray)
        features.extend([shade, prom])
        # HSV all 3 channels
        for ch_idx in range(3):
            features.extend(extract_glcm_features_fast(data['hsv_roi'][:, :, ch_idx], levels=64))
        return features
    except:
        return [0] * 70

def extract_texture_model2(data):
    """Model 2: 54 texture features (22 gray + 32 HSV H,S only)"""
    try:
        features = []
        x, y, w, h = data['bbox']
        if w <= 1 or h <= 1: return [0] * 54
        gray_roi = data['gray_roi']
        if gray_roi is None or gray_roi.size == 0: return [0] * 54
        if gray_roi.max() > 0:
            gray_roi = (gray_roi.astype(float) / gray_roi.max() * 63).astype(np.uint8)
        glcm_gray = graycomatrix(gray_roi, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                 levels=64, symmetric=True, normed=True)
        mean_props = []
        for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
            vals = graycoprops(glcm_gray, prop).flatten()
            features.extend(vals)
            mean_props.append(np.mean(vals))
        features.extend(mean_props)
        shade, prom = calc_shade_prom(glcm_gray)
        features.extend([shade, prom])
        # HSV only H and S channels
        for ch_idx in [0, 1]:
            features.extend(extract_glcm_features_fast(data['hsv_roi'][:, :, ch_idx], levels=64))
        return features
    except:
        return [0] * 54

def extract_texture_model3(data):
    """Model 3: 22 texture features (grayscale GLCM only)"""
    try:
        features = []
        x, y, w, h = data['bbox']
        if w <= 1 or h <= 1: return [0] * 22
        gray_roi = data['gray_roi']
        if gray_roi is None or gray_roi.size == 0: return [0] * 22
        if gray_roi.max() > 0:
            gray_roi = (gray_roi.astype(float) / gray_roi.max() * 63).astype(np.uint8)
        glcm_gray = graycomatrix(gray_roi, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                 levels=64, symmetric=True, normed=True)
        mean_props = []
        for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
            vals = graycoprops(glcm_gray, prop).flatten()
            features.extend(vals)
            mean_props.append(np.mean(vals))
        features.extend(mean_props)
        shade, prom = calc_shade_prom(glcm_gray)
        features.extend([shade, prom])
        return features
    except:
        return [0] * 22

def extract_all_features(img_rgb, mask):
    """Extract features for all 3 models"""
    if np.sum(mask) == 0:
        return np.zeros(88), np.zeros(72), np.zeros(40)
    data = extract_roi_once(img_rgb, mask)
    color_feats = extract_color_features(img_rgb, mask, data)  # 14 features
    shape_feats = extract_shape_features(mask)  # 4 features
    base_feats = color_feats + shape_feats  # 18 features
    
    texture1 = extract_texture_model1(data)  # 70 features
    texture2 = extract_texture_model2(data)  # 54 features
    texture3 = extract_texture_model3(data)  # 22 features
    
    model1 = np.array(base_feats + texture1)  # 88 total
    model2 = np.array(base_feats + texture2)  # 72 total
    model3 = np.array(base_feats + texture3)  # 40 total
    
    return model1, model2, model3

# ============================================================
# SIMPLE CLASSIFIER (Rule-based for demo)
# ============================================================

def classify_fruit(features, disease_percentage):
    """
    Simple rule-based classification
    In production, you would load a trained model here
    """
    # Color features analysis
    mean_v = features[5] if len(features) > 5 else 128  # HSV Value mean
    mean_s = features[4] if len(features) > 4 else 128  # HSV Saturation mean
    
    # Classification logic
    is_rotten = False
    confidence = 0.5
    
    # High disease percentage indicates rotten
    if disease_percentage > 15:
        is_rotten = True
        confidence = min(0.95, 0.6 + disease_percentage / 100)
    # Low brightness often indicates rotten
    elif mean_v < 80:
        is_rotten = True
        confidence = 0.7
    # Very low saturation can indicate decay
    elif mean_s < 40:
        is_rotten = True
        confidence = 0.65
    else:
        is_rotten = False
        confidence = max(0.6, 0.9 - disease_percentage / 50)
    
    return "Rotten" if is_rotten else "Fresh", confidence

def detect_fruit_type(img_rgb, bg_mask):
    """Detect fruit type based on dominant color"""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h = hsv[:, :, 0][bg_mask > 0]
    s = hsv[:, :, 1][bg_mask > 0]
    
    if len(h) == 0:
        return "Unknown"
    
    mean_h = np.mean(h)
    mean_s = np.mean(s)
    
    # Red/Pink -> Strawberry or Apple
    if mean_h < 15 or mean_h > 160:
        if mean_s > 100:
            return "Strawberry"
        else:
            return "Apple"
    # Yellow/Orange -> Banana
    elif 15 <= mean_h < 35:
        return "Banana"
    # Green -> Apple
    elif 35 <= mean_h < 85:
        return "Apple"
    else:
        return "Unknown"

# ============================================================
# IMAGE UTILITIES
# ============================================================

def image_to_base64(img_array):
    """Convert numpy array to base64 string"""
    img_pil = Image.fromarray(img_array.astype(np.uint8))
    buffered = BytesIO()
    img_pil.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

def process_uploaded_image(file):
    """Process uploaded image file"""
    # Read image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if img is None:
        return None, "Failed to read image"
    
    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize if too large
    max_size = 800
    h, w = img_rgb.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))
    
    return img_rgb, None

# ============================================================
# FLASK ROUTES
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Process image
    img_rgb, error = process_uploaded_image(file)
    if error:
        return jsonify({'error': error}), 400
    
    # Remove background
    bg_removed, bg_mask, hsv_cached = remove_bg(img_rgb)
    
    if np.sum(bg_mask) < 100:
        return jsonify({'error': 'Could not detect fruit in image'}), 400
    
    # Detect disease areas
    disease_mask = segment_disease(bg_removed, bg_mask, hsv_cached)
    
    # Calculate disease percentage
    fruit_pixels = np.sum(bg_mask > 0)
    disease_pixels = np.sum(disease_mask > 0)
    disease_percentage = (disease_pixels / fruit_pixels * 100) if fruit_pixels > 0 else 0
    
    # Extract features for all 3 models
    features1, features2, features3 = extract_all_features(bg_removed, bg_mask)
    
    # Detect fruit type
    fruit_type = detect_fruit_type(img_rgb, bg_mask)
    
    # Classify with all 3 models
    freshness1, confidence1 = classify_fruit(features1, disease_percentage)
    freshness2, confidence2 = classify_fruit(features2, disease_percentage)
    freshness3, confidence3 = classify_fruit(features3, disease_percentage)
    
    # Create visualization images
    original_b64 = image_to_base64(img_rgb)
    bg_removed_b64 = image_to_base64(bg_removed)
    
    disease_vis = cv2.applyColorMap(disease_mask, cv2.COLORMAP_HOT)
    disease_vis = cv2.cvtColor(disease_vis, cv2.COLOR_BGR2RGB)
    disease_b64 = image_to_base64(disease_vis)
    
    overlay = img_rgb.copy()
    overlay[disease_mask > 0] = [255, 0, 0]
    result = cv2.addWeighted(img_rgb, 0.6, overlay, 0.4, 0)
    overlay_b64 = image_to_base64(result)
    
    return jsonify({
        'success': True,
        'fruit_type': fruit_type,
        'disease_percentage': round(disease_percentage, 1),
        'models': [
            {
                'name': 'Model 1',
                'features': 88,
                'feature_breakdown': {
                    'color': 14,
                    'shape': 4,
                    'texture': 70
                },
                'texture_details': 'Grayscale GLCM (22) + HSV H,S,V GLCM (48)',
                'freshness': freshness1,
                'confidence': round(confidence1 * 100, 1)
            },
            {
                'name': 'Model 2',
                'features': 72,
                'feature_breakdown': {
                    'color': 14,
                    'shape': 4,
                    'texture': 54
                },
                'texture_details': 'Grayscale GLCM (22) + HSV H,S GLCM (32)',
                'freshness': freshness2,
                'confidence': round(confidence2 * 100, 1)
            },
            {
                'name': 'Model 3',
                'features': 40,
                'feature_breakdown': {
                    'color': 14,
                    'shape': 4,
                    'texture': 22
                },
                'texture_details': 'Grayscale GLCM only (22)',
                'freshness': freshness3,
                'confidence': round(confidence3 * 100, 1)
            }
        ],
        'images': {
            'original': original_b64,
            'bg_removed': bg_removed_b64,
            'disease_mask': disease_b64,
            'overlay': overlay_b64
        }
    })

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Fruit Freshness Classification Web App")
    print("=" * 60)
    print("Starting server at http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
