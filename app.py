"""Flask web app for backlog risk prediction."""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
import os
import sqlite3
import joblib
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from backlog_prediction.model import load_model, predict_backlog_risk

app = Flask(__name__)
app.secret_key = 'your_secret_key_here' # Change this to a random secure key in production
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')

# Load model and scaler
model_path = os.path.join('models', 'backlog_model.pkl')
scaler_path = os.path.join('models', 'scaler.pkl')

if os.path.exists(model_path):
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
else:
    model = None
    scaler = None

def get_db_connection():
    db_path = os.path.join(os.path.dirname(__file__), 'users.db')
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

@app.route('/')
def home():
    """Home page."""
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Sign up page."""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        college = request.form['college']
        course = request.form['course']

        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        
        if user:
            flash('Username already exists. Please choose a different one.')
            conn.close()
            return redirect(url_for('signup'))
            
        hashed_password = generate_password_hash(password)
        conn.execute('INSERT INTO users (username, password_hash, college, course) VALUES (?, ?, ?, ?)',
                     (username, hashed_password, college, course))
        conn.commit()
        conn.close()
        
        flash('Account created successfully! Please login.')
        return redirect(url_for('login'))
        
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page."""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()

        if user and check_password_hash(user['password_hash'], password):
            # User is authenticated
            session['user_id'] = user['id']
            session['username'] = user['username']
            return redirect(url_for('profile'))
        else:
            flash('Invalid username or password. Please try again.')
            return redirect(url_for('login'))

    return render_template('login.html')

@app.route('/logout')
def logout():
    """Logout endpoint."""
    session.clear()
    flash('You have been logged out.')
    return redirect(url_for('home'))

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    """User profile page."""
    if 'user_id' not in session:
        flash('Please login to view your profile.')
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    
    if request.method == 'POST':
        if 'profile_pic' in request.files:
            file = request.files['profile_pic']
            if file.filename != '':
                filename = secure_filename(file.filename)
                # Make filename unique so users don't overwrite others files
                filename = f"user_{session['user_id']}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                conn.execute('UPDATE users SET profile_pic = ? WHERE id = ?', (filename, session['user_id']))
                conn.commit()
                flash('Profile picture updated successfully!')
                return redirect(url_for('profile'))

    user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    conn.close()
    
    return render_template('profile.html', user=user)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for predictions."""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized. Please login first.'}), 401

    try:
        data = request.get_json()
        
        # Scale CGPA from 10.0 basis down to 4.0 basis for the ML model
        scaled_gpa = (float(data['gpa']) / 10.0) * 4.0
        
        features = [
            scaled_gpa,
            float(data['attendance']),
            int(data['difficulty']),
            float(data['study_hours'])
        ]

        if model is None or scaler is None:
            return jsonify({'error': 'Model not trained. Run python -m backlog_prediction.main first.'})

        risk, probability = predict_backlog_risk(model, scaler, features)

        return jsonify({
            'risk': int(risk),
            'probability': float(probability),
            'risk_text': 'HIGH RISK' if risk == 1 else 'LOW RISK'
        })
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)