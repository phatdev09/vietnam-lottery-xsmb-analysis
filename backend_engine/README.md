# Backend engine

Engine thống kê 5 tầng cho XSMB. Chạy được chỉ với **Python 3.11+ và NumPy**;
các backend nặng là tuỳ chọn.

## Chạy

```bash
python3 -m backend_engine.pipeline --data /path/to/xsmb.csv
python3 -m backend_engine.pipeline --quick --demo 400
python3 -m backend_engine.pipeline --no-backtest
python3 -m backend_engine.pipeline --require-fresh   # CI: thoát mã 2 nếu dữ liệu cũ
```

## Cấu hình

Mọi URL/tham số bên ngoài nằm ở `config.py` và đọc được từ biến môi trường
(xem `../config.env.example`). Hai giá trị cần sửa sau khi fork:

```python
DEFAULT_DATA_URL = "..."
PUBLIC_PREDICTIONS_URL = "https://raw.githubusercontent.com/OWNER/REPOSITORY/main/docs/predictions_next.json"
```

## Đầu ra

- `artifacts/predictions_next.json`: hợp đồng dữ liệu cho Android/website.
- `data/lottery_core.db`: lịch sử chuẩn hoá + dự đoán + backtest.
- Log: số kỳ, fold, LogLoss/Brier holdout so với baseline.

## Ghi chú kỹ thuật

- **Dữ liệu**: 27 giải → 27 đuôi 2 số; cộng dồn số lần xuất hiện của mỗi số 00–99.
  Kỳ thiếu bất kỳ giải nào bị loại; kỳ trùng giữ bản ghi cuối.
- **Chốt dữ liệu cũ**: `--require-fresh` dùng `freshness.py` (chỉ stdlib) để từ chối
  dữ liệu cũ hơn 1 ngày, hoặc dữ liệu hôm qua sau `XSMB_DRAW_CUTOFF_HOUR` (mặc định 18:00).
  Khi đó pipeline thoát mã `2` trước khi ghi JSON/upload; workflow coi đây là lần bỏ qua.
- **Nhãn**: `target_next_hit = 1` nếu số xuất hiện ít nhất một lần ở kỳ kế tiếp.
- **Không rò rỉ**: tất cả đặc trưng tại kỳ `t` chỉ dùng dữ liệu đến `t`; HMM/Weibull
  refit theo lịch tuyệt đối. Test `test_features.py` xác minh.
- **Fallback NumPy**: CART histogram, second-order boosting, logistic Adam, HMM
  Baum-Welch, Weibull profile likelihood, isotonic PAVA.
- **Backend tuỳ chọn**: `pyarrow` (parquet), `scikit-learn` (RF), `xgboost`/
  `lightgbm` (boosting), `torch` (LSTM/Transformer). Backend đã dùng được ghi trong
  `models.base_backends` / `models.sequence_model_backend`.
- **SHAP**: occlusion single-feature approximation, không phải TreeSHAP chính xác;
  trường `explanations.method` nói rõ.
- **Calibration**: chọn giữa none/Platt/Isotonic trên validation nội bộ; holdout
  cuối cùng không tham gia fit.
- **Đa xử lý**: không dùng; mọi thứ chạy tuần tự, ổn định trên điện thoại.

## Test

```bash
python3 -m pytest -q
```

## Lưu ý

Kết quả xổ số là ngẫu nhiên. Các chỉ số trên holdout thường xấp xỉ baseline
`1 − (99/100)^27`; đừng diễn giải chênh lệch nhỏ thành khả năng dự đoán.
