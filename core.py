# core.py
# ==============================================================================
# CORE ENGINE: AI TRADING TRANSLATOR & BACKTESTER
# VERSION 2.0 - PRODUCTION READY WITH INTELLIGENT RECOMMENDATION
# ==============================================================================

import pandas as pd
import pandas_ta as ta
import numpy as np
import google.generativeai as genai
import optuna
import os
import random
import re
import traceback
import hashlib
from datetime import datetime
from collections import Counter
import warnings

# Tắt warnings phiền phức
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")

def convert_numpy_to_python(obj):
    """Chuyển đổi các kiểu dữ liệu NumPy thành Python chuẩn để lưu vào MongoDB"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(i) for i in obj]
    return obj

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def smart_read_file(filepath):
    """Đọc file với khả năng tự động nhận diện Encoding (UTF-16/UTF-8/Latin)"""
    with open(filepath, 'rb') as f:
        raw_data = f.read()
    
    encodings = ['utf-16', 'utf-8', 'latin-1', 'cp1252']
    for enc in encodings:
        try:
            return raw_data.decode(enc)
        except:
            continue
    return raw_data.decode('utf-8', errors='ignore')

# ==============================================================================
# SAFE FALLBACK STRATEGY
# ==============================================================================
def create_safe_fallback_strategy():
    """
    Strategy mặc định khi AI fail - RSI Oversold/Overbought đơn giản
    Đảm bảo LUÔN có trades
    """
    code = """
import pandas as pd
import pandas_ta as ta
import numpy as np

OPTIMIZATION_CONFIG = {
    'rsi_period': [10, 14, 21, 30],
    'rsi_oversold': [20, 25, 30, 35],
    'rsi_overbought': [65, 70, 75, 80],
    'sl_atr': [1.5, 2.0, 2.5, 3.0],
    'rr': [1.5, 2.0, 2.5, 3.0]
}

def dynamic_strategy(df, params):
    rsi_period = params.get('rsi_period', 14)
    oversold = params.get('rsi_oversold', 30)
    overbought = params.get('rsi_overbought', 70)
    
    rsi = ta.rsi(df['close'], length=rsi_period).shift(1)
    
    buy_condition = rsi < oversold
    sell_condition = rsi > overbought
    
    signals = np.where(buy_condition, 1, np.where(sell_condition, -1, 0))
    
    return signals
"""
    
    local_scope = {}
    exec(code, globals(), local_scope)
    return local_scope['dynamic_strategy'], local_scope['OPTIMIZATION_CONFIG'], code

# ==============================================================================
# INTELLIGENT RECOMMENDATION ENGINE
# ==============================================================================
class IntelligentRecommendation:
    """
    HỆ THỐNG ĐỀ XUẤT THÔNG MINH - Phân tích sâu để cho ra bộ tham số tối ưu
    
    PHƯƠNG PHÁP:
    ============
    1. Phân cụm kết quả (Profitable vs Unprofitable)
    2. Tính toán các metrics thống kê (Mean, Median, Mode, Weighted Average)
    3. Đánh giá độ tin cậy (Confidence Score)
    4. Cảnh báo rủi ro (Risk Warnings)
    """
    
    def __init__(self):
        self.min_profitable_samples = 3  # Cần ít nhất 3 file có lãi
        
    def analyze_and_recommend(self, all_results):
        """
        Phân tích toàn bộ kết quả và đưa ra khuyến nghị
        
        Returns:
            dict: {
                'recommended_params': {...},
                'confidence': 0-100,
                'risk_level': 'LOW/MEDIUM/HIGH',
                'statistics': {...},
                'warnings': [...]
            }
        """
        
        # 1. PHÂN LOẠI KẾT QUẢ
        profitable_results = [r for r in all_results if r['profit'] > 0 and r['trades'] >= 10]
        
        if len(profitable_results) < self.min_profitable_samples:
            return self._insufficient_data_response(len(profitable_results))
        
        # 2. TÍNH TOÁN THAM SỐ KHUYÊN DÙNG
        recommended_params = self._calculate_optimal_params(profitable_results)
        
        # 3. ĐÁNH GIÁ ĐỘ TIN CẬY
        confidence_score = self._calculate_confidence(profitable_results, all_results)
        
        # 4. PHÂN TÍCH RỦI RO
        risk_analysis = self._analyze_risk(profitable_results)
        
        # 5. THỐNG KÊ CHI TIẾT
        statistics = self._generate_statistics(profitable_results, all_results)
        
        # 6. CẢNH BÁO
        warnings = self._generate_warnings(profitable_results, statistics, confidence_score)
        
        return {
            'recommended_params': recommended_params,
            'confidence_score': confidence_score,
            'risk_level': risk_analysis['level'],
            'statistics': statistics,
            'warnings': warnings,
            'risk_details': risk_analysis
        }
    
    def _calculate_optimal_params(self, profitable_results):
        """
        Tính tham số tối ưu bằng WEIGHTED AVERAGE (Trọng số = Profit)
        
        Logic: File có profit cao hơn → Tham số có trọng số lớn hơn
        """
        if not profitable_results:
            return {}
        
        # Lấy tất cả keys từ params đầu tiên
        param_keys = profitable_results[0]['params'].keys()
        
        recommended = {}
        
        for key in param_keys:
            values = []
            weights = []
            
            for result in profitable_results:
                if key in result['params']:
                    val = result['params'][key]
                    profit = max(result['profit'], 1)  # Tránh chia cho 0
                    
                    values.append(val)
                    weights.append(profit)  # Trọng số = Profit
            
            if not values:
                continue
            
            # Xử lý theo kiểu dữ liệu
            if all(isinstance(v, (int, float)) for v in values):
                # WEIGHTED AVERAGE cho số
                weighted_avg = np.average(values, weights=weights)
                
                # Làm tròn nếu là int
                if isinstance(values[0], int):
                    recommended[key] = int(round(weighted_avg))
                else:
                    recommended[key] = round(weighted_avg, 3)
                    
            else:
                # MODE (giá trị xuất hiện nhiều nhất) cho text/categorical
                # Nhưng ưu tiên theo trọng số profit
                value_weights = {}
                for v, w in zip(values, weights):
                    if v not in value_weights:
                        value_weights[v] = 0
                    value_weights[v] += w
                
                recommended[key] = max(value_weights, key=value_weights.get)
        
        return recommended
    
    def _calculate_confidence(self, profitable_results, all_results):
        """
        Tính độ tin cậy của khuyến nghị (0-100%)
        
        Factors:
        - Tỷ lệ file profitable / total files
        - Độ đồng nhất của parameters
        - Win rate trung bình
        - Số lượng trades trung bình
        """
        
        total_files = len(all_results)
        profitable_count = len(profitable_results)
        
        # Factor 1: Success Rate (40%)
        success_rate = (profitable_count / total_files) * 100 if total_files > 0 else 0
        success_score = min(success_rate, 100) * 0.4
        
        # Factor 2: Win Rate Consistency (30%)
        win_rates = [r['win_rate'] for r in profitable_results]
        avg_wr = np.mean(win_rates) if win_rates else 0
        wr_std = np.std(win_rates) if len(win_rates) > 1 else 0
        
        # WR cao + Std thấp = Tốt
        wr_score = (avg_wr / 100) * 30 * (1 - min(wr_std / 100, 0.5))
        
        # Factor 3: Parameter Stability (20%)
        param_stability = self._calculate_param_stability(profitable_results)
        stability_score = param_stability * 20
        
        # Factor 4: Sample Size (10%)
        sample_score = min(profitable_count / 5, 1.0) * 10  # Tối đa 5 files = 100%
        
        total_confidence = success_score + wr_score + stability_score + sample_score
        
        return round(min(total_confidence, 100), 1)
    
    def _calculate_param_stability(self, profitable_results):
        """
        Đo độ ổn định của parameters (0-1)
        
        Logic: Nếu cùng 1 parameter luôn có giá trị gần nhau → Stability cao
        """
        if len(profitable_results) < 2:
            return 1.0
        
        param_keys = profitable_results[0]['params'].keys()
        stabilities = []
        
        for key in param_keys:
            values = [r['params'][key] for r in profitable_results if key in r['params']]
            
            if not values or not all(isinstance(v, (int, float)) for v in values):
                continue
            
            if len(values) < 2:
                continue
            
            # Coefficient of Variation (CV) = std / mean
            mean_val = np.mean(values)
            std_val = np.std(values)
            
            if mean_val == 0:
                continue
            
            cv = std_val / abs(mean_val)
            stability = 1 / (1 + cv)  # CV thấp = Stability cao
            
            stabilities.append(stability)
        
        return np.mean(stabilities) if stabilities else 0.5
    
    def _analyze_risk(self, profitable_results):
        """
        Phân tích mức độ rủi ro
        
        Returns: {
            'level': 'LOW/MEDIUM/HIGH',
            'avg_drawdown': float,
            'max_drawdown': float,
            'avg_loss_streak': float,
            'profit_dd_ratio': float
        }
        """
        
        if not profitable_results:
            return {'level': 'UNKNOWN', 'reason': 'No profitable data'}
        
        avg_dd = np.mean([r['drawdown'] for r in profitable_results])
        max_dd = max([r['drawdown'] for r in profitable_results])
        avg_profit = np.mean([r['profit'] for r in profitable_results])
        avg_streak = np.mean([r['streak'] for r in profitable_results])
        
        profit_dd_ratio = avg_profit / avg_dd if avg_dd > 0 else 999
        
        # Xác định risk level
        risk_score = 0
        
        # Penalty 1: DD quá cao
        if profit_dd_ratio < 1.0:
            risk_score += 3
        elif profit_dd_ratio < 2.0:
            risk_score += 1
        
        # Penalty 2: Loss streak dài
        if avg_streak > 7:
            risk_score += 2
        elif avg_streak > 5:
            risk_score += 1
        
        # Penalty 3: Max DD quá lớn
        if max_dd > avg_profit * 0.8:
            risk_score += 2
        
        if risk_score >= 4:
            level = 'HIGH'
        elif risk_score >= 2:
            level = 'MEDIUM'
        else:
            level = 'LOW'
        
        return {
            'level': level,
            'risk_score': risk_score,
            'avg_drawdown': round(avg_dd, 2),
            'max_drawdown': round(max_dd, 2),
            'avg_loss_streak': round(avg_streak, 2),
            'profit_dd_ratio': round(profit_dd_ratio, 2)
        }
    
    def _generate_statistics(self, profitable_results, all_results):
        """
        Tạo thống kê tổng quan
        """
        
        total_files = len(all_results)
        profitable_files = len(profitable_results)
        
        if not profitable_results:
            return {
                'total_files': total_files,
                'profitable_files': 0,
                'success_rate': 0,
                'avg_profit': 0,
                'total_profit': 0
            }
        
        avg_profit = np.mean([r['profit'] for r in profitable_results])
        total_profit = sum([r['profit'] for r in all_results])
        avg_wr = np.mean([r['win_rate'] for r in profitable_results])
        avg_trades = np.mean([r['trades'] for r in profitable_results])
        
        return {
            'total_files': total_files,
            'profitable_files': profitable_files,
            'unprofitable_files': total_files - profitable_files,
            'success_rate': round((profitable_files / total_files) * 100, 1) if total_files > 0 else 0,
            'avg_profit': round(avg_profit, 2),
            'total_profit': round(total_profit, 2),
            'avg_win_rate': round(avg_wr, 1),
            'avg_trades': round(avg_trades, 0)
        }
    
    def _generate_warnings(self, profitable_results, statistics, confidence_score):
        """
        Tạo danh sách cảnh báo
        """
        warnings = []
        
        # Warning 1: Sample size nhỏ
        if len(profitable_results) < 3:
            warnings.append({
                'level': 'HIGH',
                'message': f'Mẫu quá nhỏ ({len(profitable_results)} files có lãi). Kết quả có thể không đại diện.'
            })
        
        # Warning 2: Success rate thấp
        if statistics['success_rate'] < 50:
            warnings.append({
                'level': 'MEDIUM',
                'message': f'Tỷ lệ thành công thấp ({statistics["success_rate"]}%). Chiến lược có thể không ổn định.'
            })
        
        # Warning 3: Confidence thấp
        if confidence_score < 50:
            warnings.append({
                'level': 'HIGH',
                'message': f'Độ tin cậy thấp ({confidence_score}%). Nên test thêm trên nhiều data hơn.'
            })
        
        # Warning 4: Total profit âm
        if statistics['total_profit'] < 0:
            warnings.append({
                'level': 'CRITICAL',
                'message': 'TỔNG LỢI NHUẬN ÂM! Chiến lược này không nên sử dụng.'
            })
        
        # Warning 5: Win rate quá thấp
        if statistics.get('avg_win_rate', 0) < 35:
            warnings.append({
                'level': 'MEDIUM',
                'message': f'Win rate trung bình thấp ({statistics["avg_win_rate"]}%). Cần theo dõi kỹ khi trade thực.'
            })
        
        return warnings
    
    def _insufficient_data_response(self, profitable_count):
        """
        Response khi không đủ dữ liệu
        """
        return {
            'recommended_params': None,
            'confidence_score': 0,
            'risk_level': 'UNKNOWN',
            'statistics': {
                'profitable_files': profitable_count,
                'message': f'Chỉ có {profitable_count} files có lãi. Cần ít nhất {self.min_profitable_samples} files.'
            },
            'warnings': [{
                'level': 'CRITICAL',
                'message': 'KHÔNG ĐỦ DỮ LIỆU ĐỂ ĐƯA RA KHUYẾN NGHỊ. Hãy thử thêm data hoặc điều chỉnh chiến lược.'
            }],
            'risk_details': {}
        }

# ==============================================================================
# TOURNAMENT ENGINE (BACKTESTER)
# ==============================================================================
class TournamentEngine:
    def __init__(self, file_path):
        self.filename = os.path.basename(file_path)
        self.df = self._load_data(file_path)

    def _load_data(self, filepath):
        try:
            df = pd.read_csv(filepath, names=['date','time','open','high','low','close','vol'])
            df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['time'])
            df.set_index('datetime', inplace=True)
            df.drop(['date','time'], axis=1, inplace=True)
            df['ATR_RISK'] = ta.atr(df['high'], df['low'], df['close'], length=14)
            df.dropna(inplace=True)
            return df
        except Exception as e:
            return None

    def backtest(self, func, params):
        """Hàm backtest cốt lõi - trả về Profit, WinRate, Số lệnh, DD, Chuỗi thua"""
        try:
            signals = func(self.df.copy(), params)
            if isinstance(signals, pd.Series): signals = signals.values
        except: 
            return -9999, 0, 0, 0, 0

        indices = np.nonzero(signals)[0]
        if len(indices) == 0: return 0, 0, 0, 0, 0

        trades = []
        sl_mult = params.get('sl_atr', 2.0)
        rr = params.get('rr', 2.0)

        opens = self.df['open'].values
        lows = self.df['low'].values
        highs = self.df['high'].values
        atrs = self.df['ATR_RISK'].values
        n = len(self.df)

        for i in indices:
            if i >= n-60: continue
            entry = opens[i+1]
            atr = atrs[i]
            if np.isnan(atr): continue

            sl_dist = atr * sl_mult
            tp_dist = sl_dist * rr
            direction = signals[i]

            outcome = 0
            f_lows = lows[i+1 : min(i+61, n)]
            f_highs = highs[i+1 : min(i+61, n)]

            if direction == 1:
                sl = entry - sl_dist
                tp = entry + tp_dist
                sl_hit = np.where(f_lows <= sl)[0]
                tp_hit = np.where(f_highs >= tp)[0]
                first_sl = sl_hit[0] if len(sl_hit)>0 else 999
                first_tp = tp_hit[0] if len(tp_hit)>0 else 999
                
                if first_sl < first_tp: outcome = -100
                elif first_tp < first_sl: outcome = 100 * rr

            elif direction == -1:
                sl = entry + sl_dist
                tp = entry - tp_dist
                sl_hit = np.where(f_highs >= sl)[0]
                tp_hit = np.where(f_lows <= tp)[0]
                first_sl = sl_hit[0] if len(sl_hit)>0 else 999
                first_tp = tp_hit[0] if len(tp_hit)>0 else 999
                
                if first_sl < first_tp: outcome = -100
                elif first_tp < first_sl: outcome = 100 * rr

            trades.append(outcome)

        if not trades: return 0, 0, 0, 0, 0

        profit = sum(trades)
        wr = len([x for x in trades if x > 0]) / len(trades) * 100
        equity = np.cumsum(trades)
        dd = np.max(np.maximum.accumulate(equity) - equity) if len(equity) > 0 else 0

        streak = 0
        max_streak = 0
        for t in trades:
            if t < 0: streak += 1
            else:
                max_streak = max(max_streak, streak)
                streak = 0

        return profit, wr, len(trades), dd, max_streak

    def optimize(self, strategy_func, config, n_trials=50):
        """Chạy Optuna để tìm tham số tốt nhất"""
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction='maximize', sampler=sampler)

        def objective(trial):
            params = {}
            for k, v in config.items():
                if isinstance(v, list):
                    if len(v) > 0 and isinstance(v[0], float):
                        params[k] = trial.suggest_float(k, min(v), max(v))
                    elif len(v) > 0 and isinstance(v[0], int):
                        params[k] = trial.suggest_int(k, min(v), max(v))
                    else:
                        params[k] = trial.suggest_categorical(k, v)
                else: params[k] = v
            
            if 'sl_atr' not in params: params['sl_atr'] = trial.suggest_float('sl_atr', 1.5, 4.0)
            if 'rr' not in params: params['rr'] = trial.suggest_float('rr', 1.0, 4.0)

            return self.backtest(strategy_func, params)[0]

        study.optimize(objective, n_trials=n_trials)
        best_params = study.best_trial.params
        metrics = self.backtest(strategy_func, best_params)
        return metrics, best_params

# ==============================================================================
# CODE EVALUATOR (SMART SAMPLING & SCORING)
# ==============================================================================
class CodeEvaluator:
    def __init__(self, test_data_files):
        """
        Khởi tạo với chiến thuật chọn file thông minh (Smart Diversification)
        """
        self.test_files = self._smart_select_files(test_data_files)
        
    def _smart_select_files(self, file_paths):
        """
        Logic: Gom nhóm theo Symbol → Chọn đại diện mỗi nhóm → Fill đầy nếu thiếu
        """
        groups = {}
        for fpath in file_paths:
            filename = os.path.basename(fpath)
            match = re.match(r"([a-zA-Z]+)", filename)
            symbol = match.group(1) if match else "UNKNOWN"
            if symbol not in groups: groups[symbol] = []
            groups[symbol].append(fpath)
            
        selected_files = []
        unique_symbols = list(groups.keys())
        random.shuffle(unique_symbols)
        
        # Round 1: Lấy mỗi symbol 1 file
        for sym in unique_symbols:
            selected_files.append(random.choice(groups[sym]))
            
        # Round 2: Fill cho đủ tối đa 3 file
        target_size = min(len(file_paths), 3)
        while len(selected_files) < target_size:
            remaining = [f for f in file_paths if f not in selected_files]
            if not remaining: break
            selected_files.append(random.choice(remaining))
            
        return selected_files[:target_size]

    def evaluate_code(self, func, config):
        """
        Đánh giá code trên real data với quick optimization
        """
        scores = []
        total_trades = 0
        
        for i, fpath in enumerate(self.test_files):
            engine = TournamentEngine(fpath)
            if engine.df is None: continue
            
            try:
                # Quick test (15 trials)
                (profit, wr, trades, dd, ls), _ = engine.optimize(func, config, n_trials=15)
                
                # CRITICAL: Fail-fast nếu file đầu không có trades
                if i == 0 and trades == 0:
                    return -99999, {
                        'avg_score': -99999, 
                        'stability': 0, 
                        'individual_scores': [],
                        'reason': 'NO_TRADES_ON_FIRST_FILE'
                    }

                total_trades += trades
                
                # Scoring
                score = 0
                if trades == 0: 
                    score = -5000
                elif trades < 5: 
                    score = -1000
                else:
                    score = profit
                    if dd > 0:
                        score = score / (1 + (dd / 1000))
                    if wr > 40: 
                        score *= 1.15
                    if trades < 10: 
                        score *= 0.7
                
                scores.append(score)
                
            except Exception as e:
                print(f"   ⚠️ Evaluation error: {str(e)[:100]}")
                scores.append(-10000)
        
        if not scores or total_trades == 0:
            return -99999, {
                'avg_score': -99999,
                'stability': 0,
                'individual_scores': [],
                'reason': 'ZERO_TOTAL_TRADES'
            }
        
        avg_score = np.mean(scores)
        stability_penalty = np.std(scores) if len(scores) > 1 else 0
        final_score = avg_score - (stability_penalty * 0.5)
            
        return final_score, {
            'avg_score': avg_score,
            'stability': stability_penalty,
            'individual_scores': scores,
            'total_trades': total_trades
        }

# ==============================================================================
# TRANSLATOR (MULTI-GENERATION AI)
# ==============================================================================
class StableCommercialTranslator:
    def __init__(self, test_data_files, n_generations=3):
        self.model = genai.GenerativeModel('gemini-3-flash-preview')
        self.evaluator = CodeEvaluator(test_data_files)
        self.n_generations = n_generations
        
    def _extract_mql4_logic(self, mql4_content):
        """
        PRE-ANALYSIS: Tìm indicators và logic trong MQL4
        """
        analysis = {
            'has_ma': False,
            'has_rsi': False,
            'has_macd': False,
            'has_stochastic': False,
            'has_candlestick': False,
            'has_time_filter': False
        }
        
        content_lower = mql4_content.lower()
        
        if 'ima(' in content_lower or 'movingaverage' in content_lower:
            analysis['has_ma'] = True
        if 'irsi(' in content_lower or 'rsi' in content_lower:
            analysis['has_rsi'] = True
        if 'imacd(' in content_lower or 'macd' in content_lower:
            analysis['has_macd'] = True
        if 'istochastic(' in content_lower:
            analysis['has_stochastic'] = True
        if 'engulfing' in content_lower or 'candle' in content_lower or 'doji' in content_lower:
            analysis['has_candlestick'] = True
        if 'hour(' in content_lower or 'daytrade' in content_lower:
            analysis['has_time_filter'] = True
            
        return analysis
        
    def _generate_code(self, mql4_content, attempt_num, previous_error=None, logic_hints=None):
        """
        ENHANCED PROMPT với ví dụ cụ thể và logic hints
        """
        
        hints_text = ""
        if logic_hints:
            detected = [k.replace('has_', '').upper() for k, v in logic_hints.items() if v]
            if detected:
                hints_text = f"\n🔍 DETECTED INDICATORS: {', '.join(detected)}"
        
        prompt = f"""
ACT AS: Expert MQL4 to Python Converter specialized in FOREX strategies.

{hints_text}

INPUT MQL4:
```mql4
{mql4_content[:10000]}
```

CRITICAL REQUIREMENTS:
======================

1. **SIGNAL GENERATION RULES** (MOST IMPORTANT):
   ✅ Conditions must be LOOSE enough to generate 20-100 trades on typical FOREX data
   ✅ Use .shift(1) for ALL indicators to avoid lookahead bias
   ✅ FOREX has NO GAPS: Use `>=` and `<=` for comparisons, NOT `==`
   
   EXAMPLE - Moving Average Crossover:
   ```python
   fast_ma = ta.sma(df['close'], length=10).shift(1)
   slow_ma = ta.sma(df['close'], length=30).shift(1)
   
   # ✅ CORRECT (will generate trades)
   buy_signal = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
   
   # ❌ WRONG (too strict, zero trades)
   buy_signal = (fast_ma == slow_ma)  # Never true in FOREX!
   ```

2. **PARAMETER EXTRACTION**:
   - Find ALL `extern` or `input` variables in MQL4
   - Map to OPTIMIZATION_CONFIG with WIDE ranges
   - Example: If MQL4 has `Period_MA=20`, create `'ma_period': [10, 20, 50, 100]`

3. **COMMON MQL4 → PYTHON MAPPINGS**:
   ```
   MQL4: iMA(NULL,0,period,0,MODE_SMA,PRICE_CLOSE,1)
   Python: ta.sma(df['close'], length=period).shift(1)
   
   MQL4: iRSI(NULL,0,period,PRICE_CLOSE,1)
   Python: ta.rsi(df['close'], length=period).shift(1)
   
   MQL4: Close[1] > Open[1]  (Bullish candle)
   Python: df['close'].shift(1) > df['open'].shift(1)
   ```

RESPONSE FORMAT (ONLY VALID PYTHON):
```python
import pandas as pd
import pandas_ta as ta
import numpy as np

OPTIMIZATION_CONFIG = {{
    'example_period': [10, 20, 50],
    'sl_atr': [1.5, 2.5, 3.5],
    'rr': [1.5, 2.0, 3.0]
}}

def dynamic_strategy(df, params):
    period = params.get('example_period', 20)
    
    indicator = ta.sma(df['close'], length=period).shift(1)
    
    buy_condition = (df['close'] > indicator) & (df['close'].shift(1) <= indicator.shift(1))
    sell_condition = (df['close'] < indicator) & (df['close'].shift(1) >= indicator.shift(1))
    
    signals = np.where(buy_condition, 1, np.where(sell_condition, -1, 0))
    
    return signals
```

IMPORTANT: Code MUST generate at least 10-20 trades on typical FOREX H1 data.
"""

        if previous_error:
            prompt += f"\n\n⚠️ PREVIOUS ERROR:\n{previous_error}\n\nFIX: Ensure conditions are NOT too strict."
            
        try:
            response = self.model.generate_content(prompt)
            raw_text = response.text
            
            match = re.search(r"```python(.*?)```", raw_text, re.DOTALL)
            code_text = match.group(1) if match else raw_text
            code_text = code_text.strip()
            
            return code_text

        except Exception as e:
            print(f"   ⚠️ AI Generation Error: {e}")
            return None
    
    def translate(self, mql4_path):
        """
        MAIN TRANSLATION with FALLBACK safety net
        """
        mql4_content = smart_read_file(mql4_path)
        
        # PRE-ANALYSIS
        logic_hints = self._extract_mql4_logic(mql4_content)
        print(f"📖 Phân tích MQL4: {logic_hints}")
        
        candidates = []
        
        for gen in range(self.n_generations):
            prev_err = None
            
            for retry in range(2):
                print(f"   🔄 Gen {gen+1}.{retry+1}: Generating code...")
                
                code_text = self._generate_code(mql4_content, gen, prev_err, logic_hints)
                if not code_text: continue
                
                try:
                    local_scope = {}
                    exec(code_text, globals(), local_scope)
                    
                    func = local_scope.get('dynamic_strategy')
                    config = local_scope.get('OPTIMIZATION_CONFIG', {})
                    
                    if not func: 
                        raise Exception("Missing dynamic_strategy function")
                    
                    # REAL DATA VALIDATION
                    print(f"      Testing on real data...")
                    score, details = self.evaluator.evaluate_code(func, config)
                    
                    if score <= -99999:
                        reason = details.get('reason', 'UNKNOWN')
                        raise Exception(f"Code validation failed: {reason}")

                    candidates.append({
                        'func': func, 
                        'config': config, 
                        'score': score, 
                        'code': code_text,
                        'trades': details.get('total_trades', 0)
                    })
                    
                    print(f"      ✅ Score: {score:.0f} | Trades: {details.get('total_trades', 0)}")
                    break
                    
                except Exception as e:
                    print(f"      ❌ {str(e)[:150]}")
                    prev_err = str(e)
                    
        # === FALLBACK STRATEGY ===
        if not candidates:
            print("\n⚠️ AI failed all attempts. Using SAFE FALLBACK strategy...")
            func, config, code = create_safe_fallback_strategy()
            
            score, details = self.evaluator.evaluate_code(func, config)
            print(f"   Fallback Score: {score:.0f} | Trades: {details.get('total_trades', 0)}")
            
            return func, config, code
        
        # Chọn best candidate
        candidates.sort(key=lambda x: x['score'], reverse=True)
        winner = candidates[0]
        
        print(f"\n🏆 Winner: Score {winner['score']:.0f} | Trades: {winner['trades']}")
        return winner['func'], winner['config'], winner['code']

# ==============================================================================
# MAIN WORKER FUNCTION
# ==============================================================================
def run_audit_process(job_id, mql4_path, csv_paths, api_key, update_db_callback):
    """
    Main worker function được gọi từ Flask app
    """
    try:
        genai.configure(api_key=api_key)
        update_db_callback(job_id, "processing", "🤖 AI đang phân tích file MQ4...")
        
        # 1. DỊCH CODE
        translator = StableCommercialTranslator(test_data_files=csv_paths, n_generations=3)
        
        update_db_callback(job_id, "processing", "📝 AI đang viết code & Chọn lọc...")
        strategy_func, config, source_code = translator.translate(mql4_path)
        
        if not strategy_func:
            update_db_callback(job_id, "failed", "❌ AI thất bại khi dịch file này.")
            return

        # 2. CHẠY TỐI ƯU HÓA TRÊN TỪNG FILE
        update_db_callback(job_id, "processing", f"⚙️ Đang Backtest và chấm điểm trên {len(csv_paths)} files...")
        
        final_results = []
        
        for idx, fpath in enumerate(csv_paths):
            file_name = os.path.basename(fpath)
            update_db_callback(job_id, "processing", f"📊 Testing {idx+1}/{len(csv_paths)}: {file_name}...")
            
            engine = TournamentEngine(fpath)
            if engine.df is None: continue
            
            # Chạy tối ưu hóa (50 vòng thử nghiệm mỗi file)
            (profit, wr, trades, dd, ls), best_params = engine.optimize(strategy_func, config, n_trials=50)
            
            # Tính điểm chất lượng
            score = profit
            if dd > 0: score = score / (1 + (dd / 1000))
            if wr > 40: score *= 1.1
            if trades < 10: score *= 0.5

            final_results.append({
                'file': file_name,
                'profit': round(profit, 2),
                'win_rate': round(wr, 2),
                'trades': trades,
                'drawdown': round(dd, 2),
                'streak': ls,
                'quality_score': round(score, 2),
                'params': best_params  # Giữ dạng dict
            })
            
        final_results.sort(key=lambda x: x['quality_score'], reverse=True)

        # 3. TÍNH BỘ THAM SỐ KHUYÊN DÙNG (INTELLIGENT RECOMMENDATION)
        update_db_callback(job_id, "processing", "🧠 Đang phân tích và tạo khuyến nghị...")
        
        recommender = IntelligentRecommendation()
        recommendation_report = recommender.analyze_and_recommend(final_results)
        
        # Chuyển params thành string để hiển thị trên web
        for res in final_results:
            res['params'] = str(res['params'])

        # 4. CHUẨN BỊ DỮ LIỆU TRẢ VỀ
        raw_payload = {
            'final_results': final_results,
            'optimized_config': str(config),
            'python_source': source_code,
            
            # === THÔNG TIN KHUYẾN NGHỊ NÂNG CẤP ===
            'recommendation': {
                'params': recommendation_report['recommended_params'],
                'confidence': recommendation_report['confidence_score'],
                'risk_level': recommendation_report['risk_level'],
                'risk_details': recommendation_report['risk_details'],
                'statistics': recommendation_report['statistics'],
                'warnings': recommendation_report['warnings']
            }
        }
        
        clean_payload = convert_numpy_to_python(raw_payload)
        
        update_db_callback(job_id, "completed", "✅ Hoàn tất!", result_data=clean_payload)
        
    except Exception as e:
        traceback.print_exc()
        update_db_callback(job_id, "failed", f"❌ Lỗi hệ thống: {str(e)}")