# Biểu diễn mức ký tự có giúp nhận dạng thực thể mới và hiếm trên mạng xã hội?

**Nghiên cứu thực nghiệm trên bộ dữ liệu WNUT-17 (câu hỏi nghiên cứu Q1)**

Bài tập lớn – Khoa Khoa học ứng dụng, Trường Đại học Kinh tế – Kỹ thuật Công nghiệp · Lớp DHKL17A2HN

| Họ và tên | Mã sinh viên |
| --- | --- |
| Nguyễn Tiến Dũng | 23174600107 |
| Bùi Mạnh Dương | 23174600078 |
| Đào Thị Hà Vy | 23174600093 |
| Trương Thị Thu Hoài | 23174600054 |

---

## Câu hỏi nghiên cứu

**Q1:** Biểu diễn mức ký tự (character-level representation) có giúp mô hình nhận dạng thực thể có tên (NER) xử lý tốt hơn các thực thể **chưa gặp** và **hiếm** hay không?

Thay vì chỉ so F1 tổng, mỗi thực thể trong tập test được gán vào nhóm khó/dễ (chứa từ chưa gặp trong train, chứa từ ngoài GloVe, thực thể mới hoàn toàn…), và giả thuyết được kiểm định trực tiếp qua **tương tác** Δ(nhóm khó) − Δ(nhóm dễ) bằng paired bootstrap (2.000 lần, CI 95%).

## Kết quả chính

| Mô hình | Kiểu đầu vào | F1 test (TB 3 seed) |
| --- | --- | --- |
| BERTweet | subword, học trước trên tweet | **0,583** |
| RoBERTa | subword | 0,560 |
| BiLSTM-CRF + Char-CNN + chữ hoa | từ + ký tự | 0,399 |
| CANINE | ký tự | 0,389 |
| ByT5 | byte | 0,387 |
| BiLSTM-CRF + đặc trưng chữ hoa | từ | 0,382 |
| BiLSTM-CRF + Char-BiLSTM | từ + ký tự | 0,382 |
| BiLSTM-CRF + Char-CNN | từ + ký tự | 0,371 |
| BiLSTM-CRF (baseline) | từ | 0,338 |
| BiLSTM-CRF cùng số tham số, không ký tự | từ | 0,333 |

![F1 các mô hình](docs/f1_models.png)

1. **Với BiLSTM-CRF, phần lớn lợi ích của ký tự đến từ thông tin chữ hoa.** Ký tự tăng F1 +3,3 đến +4,4 điểm, nhưng chỉ thêm đặc trưng chữ hoa đã được +4,4. Khi đã có chữ hoa, ký tự chỉ thêm +1,7 điểm (p=0,005), và không tập trung có ý nghĩa vào nhóm khó.
2. **Khi có nhóm seen thật (thí nghiệm resplit),** ký tự giúp nhóm seen (+10,6 điểm recall) nhiều hơn unseen (+5,0) – ngược giả thuyết.
3. **Với Transformer,** mô hình ký tự/byte kém subword khoảng 17 điểm F1, nhưng **ByT5 gần như không bị ảnh hưởng bởi từ lạ**: ở nhóm thực thể có từ ngoài GloVe, khoảng cách recall với RoBERTa thu hẹp từ 14,8 xuống 3,4 điểm (tương tác +11,4, CI [5,2; 17,2], p<0,001). Lợi thế nằm ở việc *phát hiện* thực thể, chưa phải *phân loại* đúng.

![Kiểm định tương tác](docs/forest.png)

## Cấu trúc thư mục

```
├── run.py                  # điều phối toàn bộ thí nghiệm
├── src/
│   ├── common.py           # đọc/ghi CoNLL, trích thực thể, định nghĩa nhóm
│   ├── eda.py              # GĐ1: thống kê dữ liệu
│   ├── groups.py           # GĐ2: gán nhóm seen/unseen/OOV…
│   ├── models_lstm.py      # BiLSTM-CRF + Char-CNN / Char-BiLSTM + đặc trưng chữ hoa
│   ├── train_lstm.py       # huấn luyện BiLSTM-CRF
│   ├── train_tf.py         # fine-tune BERTweet / RoBERTa / CANINE / ByT5
│   ├── metrics.py          # F1 mức thực thể, surface F1, đếm theo nhóm
│   ├── compare.py          # so sánh theo nhóm, paired bootstrap, tương tác, Holm
│   ├── error_analysis.py   # phân tích lỗi
│   ├── resplit.py          # thí nghiệm phụ có nhóm seen thật
│   ├── report.py           # báo cáo nháp tự động
│   ├── selftest.py         # kiểm tra CRF bằng vét cạn, kiểm tra metrics
│   └── download_embeddings.py
├── data/                   # WNUT-17 (train / dev / test)
├── data_resplit/           # tập tách lại cho thí nghiệm resplit
├── outputs/                # dự đoán, metrics, bảng, biểu đồ (test chính thức)
├── outputs_resplit/        # kết quả thí nghiệm resplit
├── docs/                   # hướng dẫn chạy chi tiết, hình minh họa
└── KAGGLE.md               # hướng dẫn chạy nhánh Transformer trên GPU
```

## Cách chạy lại

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install torch
pip install -r requirements.txt

python run.py check      # kiểm tra môi trường + tự kiểm tra CRF/metrics
python run.py emb        # tải GloVe Twitter 100d, chỉ giữ phần cần dùng
python run.py data       # EDA + chia nhóm
python run.py lstm       # BiLSTM-CRF (CPU được)
python run.py tf         # Transformer (cần GPU; xem KAGGLE.md)
python run.py resplit    # thí nghiệm phụ
python run.py analyze    # so sánh, bootstrap, phân tích lỗi
```

Toàn bộ file dự đoán (`outputs/runs/<mô hình>/seed<k>/test_pred.tsv`) đã có sẵn trong kho, nên có thể chạy riêng `python run.py analyze` để tính lại mọi bảng và hình mà không cần huấn luyện lại. Hướng dẫn chi tiết cho máy không có GPU: [`docs/HUONG_DAN_CHAY_LAPTOP.md`](docs/HUONG_DAN_CHAY_LAPTOP.md).

## Thiết lập thí nghiệm

- **Dữ liệu:** WNUT-17 – train 3.394 câu, dev 1.009, test 1.287; tập test chỉ có 20/1.079 thực thể seen.
- **BiLSTM-CRF:** GloVe Twitter 100d, BiLSTM 200 đơn vị, Adam 1e-3, tối đa 30 epoch, dừng sớm theo F1 dev; 6 biến thể × 3 seed; chạy trên CPU.
- **Transformer:** AdamW 3e-5 (ByT5: 1e-4), tối đa 10 epoch, dừng sớm theo F1 dev; 4 mô hình × 3 seed; Google Colab GPU T4.
- **Đánh giá:** F1 mức thực thể (khớp biên + loại); recall theo nhóm; paired bootstrap 2.000 lần; hiệu chỉnh Holm.

## Tài liệu tham khảo chính

- Derczynski et al. (2017). Results of the WNUT2017 Shared Task on Novel and Emerging Entity Recognition. *W-NUT*.
- Lample et al. (2016). Neural Architectures for Named Entity Recognition. *NAACL*.
- Ma & Hovy (2016). End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF. *ACL*.
- Nguyen et al. (2020). BERTweet: A pre-trained language model for English Tweets. *EMNLP Demos*.
- Clark et al. (2022). CANINE. *TACL*. · Xue et al. (2022). ByT5. *TACL*.

Dữ liệu trong `data/` thuộc WNUT 2017 shared task (Derczynski et al., 2017), được giữ nguyên để tái lập kết quả.
