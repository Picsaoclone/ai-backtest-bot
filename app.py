# app.py
# ==============================================================================
# WEB SERVER: FLASK + MONGODB CONTROL CENTER
# ==============================================================================

import os
import threading
import uuid
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from pymongo import MongoClient
from werkzeug.utils import secure_filename

# IMPORT HÀM XỬ LÝ TỪ CORE
# Đảm bảo file core.py nằm cùng thư mục
try:
    from core import run_audit_process
except ImportError:
    print("❌ LỖI: Không tìm thấy file core.py. Vui lòng tạo file core.py trước.")
    exit()

# 1. CẤU HÌNH SERVER
app = Flask(__name__)
app.secret_key = 'CHANGE_THIS_SECRET_KEY_IN_PRODUCTION' # Khóa bảo mật cho session

# Cấu hình thư mục upload
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- QUAN TRỌNG: ĐIỀN API KEY VÀO ĐÂY ---
# Bạn có thể lấy key từ: https://aistudio.google.com/app/apikey
GOOGLE_API_KEY = "AIzaSyDVvWD55Gf8QBYxAXQILnxGM6-tQrTwZd8" 

# 2. KẾT NỐI DATABASE (MONGODB)
try:
    # Mặc định localhost:27017. Nếu dùng Docker hoặc Atlas thì đổi URI này.
    mongo_uri = os.environ.get('MONGO_URI', "mongodb+srv://pudathepanda2131_db_user:MAT_KHAU_MOI_CUA_BAN@cluster0.4o1kt2u.mongodb.net/")
    client = MongoClient(mongo_uri)
    db = client['ai_trading_db']
    jobs_col = db['jobs']
    print("✅ Đã kết nối MongoDB thành công.")
except Exception as e:
    print(f"❌ Lỗi kết nối MongoDB: {e}")
    exit()

# 3. HÀM CẬP NHẬT TRẠNG THÁI (CALLBACK)
# Hàm này sẽ được truyền vào core.py để Worker gọi ngược lại cập nhật tiến độ
def update_job_status(job_id, status, message, result_data=None):
    """
    Cập nhật trạng thái job vào MongoDB
    """
    update_payload = {
        "status": status,
        "logs": message,
        "updated_at": datetime.now()
    }
    
    # Nếu có kết quả (khi hoàn thành), lưu vào DB
    if result_data:
        update_payload["results"] = result_data
        
    jobs_col.update_one(
        {"_id": job_id}, 
        {"$set": update_payload}
    )
    print(f"🔄 [Job {job_id[:8]}...] Status: {status} | Msg: {message}")

# 4. CÁC ROUTES (ĐƯỜNG DẪN WEB)

@app.route('/')
def index():
    """Trang chủ: Hiển thị form upload và danh sách Jobs"""
    # Lấy danh sách jobs, sắp xếp mới nhất lên đầu
    jobs = list(jobs_col.find().sort("created_at", -1))
    return render_template('index.html', jobs=jobs)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Xử lý upload file MQ4 và NGUYÊN FOLDER CSV"""
    # 1. Kiểm tra input
    # Lưu ý: name bên HTML đổi thành 'csv_folder' thì ở đây cũng phải đổi theo
    if 'mq4_file' not in request.files or 'csv_folder' not in request.files:
        flash('❌ Thiếu file input!')
        return redirect(request.url)
    
    mq4 = request.files['mq4_file']
    # Lấy danh sách tất cả file trong folder
    folder_files = request.files.getlist('csv_folder') 
    client_name = request.form.get('client_name', 'Khách vãng lai')

    if mq4.filename == '':
        flash('❌ Chưa chọn file MQ4')
        return redirect(request.url)

    # Kiểm tra API Key
    if "YOUR_GEMINI_API_KEY" in GOOGLE_API_KEY:
        flash('⚠️ CẢNH BÁO: Chưa cấu hình API Key!')

    try:
        job_id = str(uuid.uuid4())
        
        # 2. Lưu file MQ4
        mq4_filename = secure_filename(mq4.filename)
        mq4_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{job_id}_{mq4_filename}")
        mq4.save(mq4_path)
        
        # 3. Xử lý FOLDER CSV (Lọc chỉ lấy file .csv)
        csv_paths = []
        for file in folder_files:
            # Bỏ qua file rỗng hoặc không phải csv
            if not file.filename or not file.filename.lower().endswith('.csv'):
                continue
            
            # Xử lý tên file (file trong folder thường có dạng "TenFolder/TenFile.csv")
            # secure_filename sẽ biến nó thành "TenFolder_TenFile.csv" -> Rất an toàn
            original_name = os.path.basename(file.filename) # Lấy tên file gốc bỏ qua tên folder cha
            safe_name = secure_filename(original_name)
            
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{job_id}_{safe_name}")
            file.save(save_path)
            csv_paths.append(save_path)

        # Nếu không tìm thấy file csv nào trong folder
        if not csv_paths:
            flash('❌ Trong folder bạn chọn không có file .csv nào!')
            return redirect(url_for('index'))

        # 4. Lưu vào DB
        job_doc = {
            "_id": job_id,
            "client": client_name,
            "strategy_name": mq4.filename,
            "status": "pending",
            "logs": f"Đã nhận {len(csv_paths)} file dữ liệu. Đang chờ xử lý...",
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
            "csv_count": len(csv_paths),
            "results": None
        }
        jobs_col.insert_one(job_doc)

        # 5. Khởi chạy Worker
        thread = threading.Thread(
            target=run_audit_process, 
            args=(job_id, mq4_path, csv_paths, GOOGLE_API_KEY, update_job_status)
        )
        thread.daemon = True
        thread.start()

        flash(f'✅ Đã upload folder thành công ({len(csv_paths)} files). Job ID: {job_id}')
        return redirect(url_for('index'))

    except Exception as e:
        flash(f'❌ Lỗi hệ thống: {str(e)}')
        return redirect(url_for('index'))
    
@app.route('/report/<job_id>')
def report(job_id):
    """Trang xem chi tiết báo cáo"""
    job = jobs_col.find_one({"_id": job_id})
    if not job:
        return "❌ Không tìm thấy Job ID này.", 404
    
    return render_template('report.html', job=job)

@app.route('/delete/<job_id>')
def delete_job(job_id):
    """Xóa job và file rác (Optional)"""
    # Trong thực tế nên xóa cả file trong thư mục uploads để tiết kiệm ổ cứng
    jobs_col.delete_one({"_id": job_id})
    flash('Đã xóa job khỏi danh sách.')
    return redirect(url_for('index'))

# 5. CHẠY SERVER
if __name__ == '__main__':
    # Debug=True giúp tự reload khi sửa code, nhưng không nên dùng production
    print("🚀 Server đang chạy tại http://localhost:5000")
    app.run(debug=True, port=5000)