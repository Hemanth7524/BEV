import os
import uuid
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, session, flash
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras import layers, Model

app = Flask(__name__)
app.secret_key = 'bev_secret_2024'

# ── MySQL Config ───────────────────────────────────────────────
DB_CONFIG = {
    'host':     'localhost',
    'user':     'root',
    'password': '',
    'database': 'bev_db'
}

def get_db():
    return mysql.connector.connect(**DB_CONFIG)

# ── Upload Config ──────────────────────────────────────────────
UPLOAD_FOLDER = os.path.join('static', 'uploads')
RESULT_FOLDER = os.path.join('static', 'results')
ALLOWED_EXT   = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ── BEV Config ─────────────────────────────────────────────────
IMG_SIZE     = 256
NUM_CLASSES  = 5
CLASS_NAMES  = ['Background', 'Road', 'Lane', 'Vehicle', 'Pedestrian']
CLASS_COLORS = [[20,20,20],[128,64,128],[255,200,0],[0,120,255],[255,60,60]]
MODEL_PATH   = os.path.join('models', 'bev_model.h5')


# ── Build U-Net (same architecture as training) ────────────────
def conv_block(x, f, drop=0.0):
    x = layers.Conv2D(f, 3, padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    if drop:
        x = layers.Dropout(drop)(x)
    x = layers.Conv2D(f, 3, padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_unet(h, w, nc):
    inp = layers.Input((h, w, 3), name='input_image')
    e1 = conv_block(inp, 32);            p1 = layers.MaxPooling2D(2)(e1)
    e2 = conv_block(p1,  64);            p2 = layers.MaxPooling2D(2)(e2)
    e3 = conv_block(p2, 128, drop=0.2);  p3 = layers.MaxPooling2D(2)(e3)
    e4 = conv_block(p3, 256, drop=0.2);  p4 = layers.MaxPooling2D(2)(e4)
    b  = conv_block(p4, 512, drop=0.3)
    u4 = layers.Concatenate()([layers.UpSampling2D(2)(b),  e4]); d4 = conv_block(u4, 256)
    u3 = layers.Concatenate()([layers.UpSampling2D(2)(d4), e3]); d3 = conv_block(u3, 128)
    u2 = layers.Concatenate()([layers.UpSampling2D(2)(d3), e2]); d2 = conv_block(u2,  64)
    u1 = layers.Concatenate()([layers.UpSampling2D(2)(d2), e1]); d1 = conv_block(u1,  32)
    out = layers.Conv2D(nc, 1, activation='softmax', name='bev_output')(d1)
    return Model(inputs=inp, outputs=out, name='BEVNet_UNet')


# ── Load Model ─────────────────────────────────────────────────
model = None
if os.path.exists(MODEL_PATH):
    try:
        m = build_unet(IMG_SIZE, IMG_SIZE, NUM_CLASSES)
        m.load_weights(MODEL_PATH)
        model = m
        print(f"Model loaded OK from {MODEL_PATH}")
    except Exception as e:
        print(f"Model load error: {e}")
else:
    print(f"Model not found at {MODEL_PATH}")


# ── Helpers ────────────────────────────────────────────────────
def allowed_file(fn):
    return '.' in fn and fn.rsplit('.', 1)[1].lower() in ALLOWED_EXT

def label_to_rgb(label):
    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    for i, c in enumerate(CLASS_COLORS):
        rgb[label == i] = c
    return rgb

def run_bev_inference(img_path):
    img     = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    arr     = np.array(img, dtype=np.float32) / 255.0
    pred    = model.predict(arr[np.newaxis], verbose=0)[0]
    cls_map = np.argmax(pred, axis=-1).astype(np.uint8)
    bev_rgb = label_to_rgb(cls_map)
    cx, cy  = IMG_SIZE // 2, IMG_SIZE // 2
    cv2.rectangle(bev_rgb,   (cx-6, cy-8), (cx+6, cy+8), (255,255,255), -1)
    cv2.rectangle(bev_rgb,   (cx-5, cy-7), (cx+5, cy+7), (40,40,40),    2)
    cv2.putText(bev_rgb, 'N', (cx-5, 14),  cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
    cv2.arrowedLine(bev_rgb, (cx, 22), (cx, 6), (255,255,255), 1, tipLength=0.45)
    total = cls_map.size
    stats = {
        'bg_pct':      round(100*(cls_map==0).sum()/total, 1),
        'road_pct':    round(100*(cls_map==1).sum()/total, 1),
        'lane_pct':    round(100*(cls_map==2).sum()/total, 1),
        'vehicle_pct': round(100*(cls_map==3).sum()/total, 1),
        'ped_pct':     round(100*(cls_map==4).sum()/total, 1),
    }
    fname = f"bev_{uuid.uuid4().hex[:8]}.png"
    cv2.imwrite(os.path.join(RESULT_FOLDER, fname),
                cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2BGR))
    return fname, stats


# ── Auth ───────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        conn = get_db(); cur = conn.cursor()
        cur.execute("SELECT id, password, full_name, role FROM users WHERE username=%s", (username,))
        user = cur.fetchone()
        cur.close(); conn.close()
        if user and check_password_hash(user[1], password):
            session['user_id']   = user[0]
            session['full_name'] = user[2]
            session['role']      = user[3]
            session['username']  = username
            return redirect(url_for('dashboard'))
        flash('Invalid username or password.', 'error')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))


# ── Dashboard ──────────────────────────────────────────────────
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM predictions WHERE user_id=%s", (session['user_id'],))
    my_count = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM predictions")
    total_count = cur.fetchone()[0]
    cur.execute("""
        SELECT input_image, result_image, road_pct, vehicle_pct, ped_pct, created_at
        FROM predictions WHERE user_id=%s ORDER BY created_at DESC LIMIT 5
    """, (session['user_id'],))
    recent = cur.fetchall()
    cur.close(); conn.close()
    return render_template('dashboard.html',
                           my_count=my_count, total_count=total_count,
                           recent=recent, model_loaded=(model is not None))


# ── Upload & Predict ───────────────────────────────────────────
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    if model is None:
        flash('Model not loaded. Place bev_model.h5 in models/ folder.', 'error')
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file selected.', 'error')
            return redirect(request.url)
        f = request.files['image']
        if f.filename == '' or not allowed_file(f.filename):
            flash('Please upload a valid image (jpg, png).', 'error')
            return redirect(request.url)
        fname    = f"{uuid.uuid4().hex[:8]}_{secure_filename(f.filename)}"
        img_path = os.path.join(UPLOAD_FOLDER, fname)
        f.save(img_path)
        try:
            result_fname, stats = run_bev_inference(img_path)
            conn = get_db(); cur = conn.cursor()
            cur.execute("""
                INSERT INTO predictions
                (user_id, input_image, result_image, road_pct, lane_pct, vehicle_pct, ped_pct, bg_pct)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            """, (session['user_id'], fname, result_fname,
                  stats['road_pct'], stats['lane_pct'],
                  stats['vehicle_pct'], stats['ped_pct'], stats['bg_pct']))
            conn.commit()
            pred_id = cur.lastrowid
            cur.close(); conn.close()
            return redirect(url_for('result', pred_id=pred_id))
        except Exception as e:
            flash(f'Prediction error: {str(e)}', 'error')
            return redirect(request.url)
    return render_template('upload.html')


# ── Result ─────────────────────────────────────────────────────
@app.route('/result/<int:pred_id>')
def result(pred_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    conn = get_db(); cur = conn.cursor()
    cur.execute("""
        SELECT input_image, result_image, road_pct, lane_pct, vehicle_pct, ped_pct, bg_pct, created_at
        FROM predictions WHERE id=%s AND user_id=%s
    """, (pred_id, session['user_id']))
    row = cur.fetchone()
    cur.close(); conn.close()
    if not row:
        flash('Result not found.', 'error')
        return redirect(url_for('dashboard'))
    return render_template('result.html', row=row, pred_id=pred_id)


# ── History ────────────────────────────────────────────────────
@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    conn = get_db(); cur = conn.cursor()
    if session['role'] != 'admin':
        cur.execute("""
            SELECT p.id, u.username, p.input_image, p.result_image,
                   p.road_pct, p.vehicle_pct, p.ped_pct, p.created_at
            FROM predictions p JOIN users u ON p.user_id=u.id
            WHERE p.user_id=%s ORDER BY p.created_at DESC
        """, (session['user_id'],))
    else:
        cur.execute("""
            SELECT p.id, u.username, p.input_image, p.result_image,
                   p.road_pct, p.vehicle_pct, p.ped_pct, p.created_at
            FROM predictions p JOIN users u ON p.user_id=u.id
            ORDER BY p.created_at DESC
        """)
    rows = cur.fetchall()
    cur.close(); conn.close()
    return render_template('history.html', rows=rows)


# ── Admin: Manage Users ────────────────────────────────────────
@app.route('/admin/users')
def admin_users():
    if session.get('role') != 'admin':
        return redirect(url_for('dashboard'))
    conn = get_db(); cur = conn.cursor()
    cur.execute("SELECT id, username, full_name, email, role, created_at FROM users ORDER BY id")
    users = cur.fetchall()
    cur.close(); conn.close()
    return render_template('admin_users.html', users=users)


if __name__ == '__main__':
    app.run(debug=True)