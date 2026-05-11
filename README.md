# AI Backtest Bot (Gemini-powered MQL4 Strategy Auditor)

> Source code nằm trong thư mục [ai-backtest-bot-main/](ai-backtest-bot-main/).

Web app giúp **thẩm định (audit) chiến thuật Forex** bằng cách:

1. Upload **EA/strategy MT4 (.mq4)**
2. Upload **một folder dữ liệu CSV** (nhiều symbol / nhiều timeframe)
3. Dùng **AI (Google Gemini)** để **dịch logic MQL4 → Python strategy**
4. Chạy **backtest + tối ưu tham số** (Optuna) trên từng file dữ liệu
5. Tổng hợp kết quả và tạo **khuyến nghị tham số + mức rủi ro + độ tin cậy**

> Điểm nhấn của dự án là “AI-assisted strategy auditing”: AI không chỉ dịch code, mà còn được kiểm tra bằng backtest nhanh trên data thật để giảm rủi ro “dịch sai nhưng vẫn chạy”.

---

## AI được dùng ở đâu?

AI nằm ở bước **dịch chiến thuật** trong [ai-backtest-bot-main/core.py](ai-backtest-bot-main/core.py):

- Model: `gemini-3-flash-preview` (thông qua thư viện `google-generativeai`)
- Nhiệm vụ:
  - Đọc nội dung `.mq4`
  - Sinh ra Python code theo format chuẩn gồm:
    - `OPTIMIZATION_CONFIG`: dải tham số để tối ưu
    - `dynamic_strategy(df, params)`: hàm tạo tín hiệu `1/-1/0`
- Cơ chế “ổn định hóa” (giảm hallucination):
  - **Multi-generation**: sinh nhiều ứng viên code (`n_generations`)
  - **Validate trên dữ liệu thật**: mỗi ứng viên được backtest nhanh trên một tập CSV đại diện (diversification theo symbol)
  - Chỉ chọn **ứng viên có score tốt và có trades**
  - Nếu AI fail toàn bộ: tự động dùng **fallback strategy an toàn** (RSI oversold/overbought) để hệ thống không bị “dead end”

Phần **khuyến nghị tham số** (recommendation) là engine thống kê (không phải LLM):

- Gom kết quả profitable, tính weighted-average theo profit
- Tạo `confidence_score`, `risk_level`, cảnh báo rủi ro

---

## Kiến trúc nhanh

- [ai-backtest-bot-main/app.py](ai-backtest-bot-main/app.py): Flask web server, upload file/folder, tạo job, lưu trạng thái vào MongoDB
- [ai-backtest-bot-main/core.py](ai-backtest-bot-main/core.py): AI translator + backtest engine + tối ưu tham số + recommendation engine
- [ai-backtest-bot-main/templates/](ai-backtest-bot-main/templates/): UI (Bootstrap)
- [ai-backtest-bot-main/uploads/](ai-backtest-bot-main/uploads/): nơi lưu file sau upload

Luồng xử lý:

1. User upload `.mq4` + folder `.csv`
2. Flask tạo `job` trong MongoDB
3. Worker thread chạy `run_audit_process(...)`
4. AI dịch `.mq4` → Python strategy (có validate)
5. Optuna tối ưu tham số trên từng CSV
6. Lưu kết quả vào MongoDB và hiển thị trang report

---

## Yêu cầu dữ liệu CSV

Engine đọc CSV theo format **không header** với đúng 7 cột theo thứ tự:

`date, time, open, high, low, close, vol`

Ví dụ một dòng:

`2024.01.01,00:00,1.09012,1.09055,1.08990,1.09030,123`

---

## Cài đặt & chạy (Windows)

### 1) Tạo môi trường và cài dependencies

```bash
cd ai-backtest-bot-main
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Cấu hình biến môi trường

Bắt buộc:

- `GOOGLE_API_KEY`: API key cho Gemini (Google AI Studio)
- `MONGO_URI`: MongoDB connection string
- `FLASK_SECRET_KEY`: secret key cho Flask session

PowerShell:

```powershell
$env:GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
$env:MONGO_URI = "mongodb://127.0.0.1:27017/"
$env:FLASK_SECRET_KEY = "change-me"
```

CMD:

```bat
set GOOGLE_API_KEY=YOUR_GEMINI_API_KEY
set MONGO_URI=mongodb://127.0.0.1:27017/
set FLASK_SECRET_KEY=change-me
```

> Repo đã được chỉnh để **không hard-code secrets** trong [ai-backtest-bot-main/app.py](ai-backtest-bot-main/app.py). Đừng commit key lên GitHub.

### 3) Chạy web server

```bash
python app.py
```

Mở: http://localhost:5000

---

## Công nghệ sử dụng

- Backend/UI: Flask + Jinja2 + Bootstrap
- Data/Indicators: `pandas`, `numpy`, `pandas_ta`
- AI: `google-generativeai` (Gemini)
- Optimization: `optuna` (TPE sampler)
- Storage: MongoDB (`pymongo`)

---

## Lưu ý an toàn

- Đây là dự án R&D/backtest. **Không phải lời khuyên đầu tư**.
- AI có thể dịch sai logic hoặc hiểu sai `mq4`. Bạn nên review phần Python source trong report trước khi dùng thực tế.
- Backtest dựa trên dữ liệu lịch sử; hiệu suất quá khứ không đảm bảo tương lai.
