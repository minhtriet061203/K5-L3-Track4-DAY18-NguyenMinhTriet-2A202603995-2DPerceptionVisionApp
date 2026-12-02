# Trợ lý biển báo cho tài xế (phát hiện 5 nhóm biển báo Việt Nam)

## 1. Ý tưởng
App chạy trên video dashcam hoặc ảnh chụp đường phố Việt Nam, phát hiện biển báo và xếp vào 5 nhóm theo QCVN 41: **P** (biển cấm), **W** (biển nguy hiểm), **R** (biển hiệu lệnh), **I** (biển chỉ dẫn), **S** (biển phụ). Người dùng là tài xế hoặc người học lái xe. App cảnh báo ngay khi gặp biển cấm hoặc biển nguy hiểm, các nhóm còn lại chỉ hiện thông tin.

Bỏ sót biển cấm hoặc biển nguy hiểm là lỗi đắt nhất, nên chỉ số mục tiêu là **recall của nhóm P và W ≥ 0.8 trên tập test chưa thấy** (IoU ≥ 0.5, tại ngưỡng confidence app dùng). Precision đặt sau recall, vì luật bật cảnh báo sau N frame liên tiếp sẽ lọc bớt báo nhầm lẻ tẻ.

## 2. Dữ liệu (data card)
- **Nguồn:** dataset biển báo của nhóm trong dự án SignGuard VN, lưu trên Roboflow (`daohuys-workspace/sign-group`, version 5). Ảnh do nhóm thu thập (frame từ video và ảnh đường phố, cùng một ít ảnh chụp màn hình và ảnh tải từ web, có tên dạng `Screenshot-…`, `bien-bao-…`, `img-…`). Ảnh được **nhóm gán nhãn tay** theo 5 nhóm I/P/R/S/W. Thành viên tham gia gán nhãn: <!-- TODO: điền tên các thành viên và phần bạn tự gán -->.
- **Phần tôi làm trong bài này:** tải bản v5, kiểm tra thì thấy split gốc của Roboflow là **chia ngẫu nhiên theo ảnh** (cùng một nguồn `ds00…ds07` có mặt ở cả train, valid và test). Tôi **chia lại theo nguồn** để test không có "anh em" trong train, sau đó đếm nhãn và kiểm tra trùng ảnh gốc giữa các split (bằng 0).
- **Số lượng:** 5.710 ảnh, 8 nguồn chính `ds00…ds07` cộng khoảng 30 ảnh lẻ.

| Split | Nguồn | Ảnh | I | P | R | S | W |
|---|---|---:|---:|---:|---:|---:|---:|
| train | ds01, ds02, ds03, ds05, ds06 + ảnh lẻ | 3.819 | 1.396 | 2.799 | 572 | 923 | 2.932 |
| valid | ds04 | 1.110 | 255 | 870 | 462 | 220 | 587 |
| test | ds00, ds07 | 781 | 168 | 1.011 | 321 | 137 | 201 |

- **Vì sao không rò rỉ:** mỗi nguồn `dsXX` nằm trọn trong một split. Frame của cùng một nguồn không bị tách ra hai bên train và test.
- **Hạn chế của dữ liệu:** phân bố class giữa các split lệch nhau (test nhiều P, train ít R). Nhãn do nhiều người gán nên có thể không thống nhất giữa các nguồn (xem mục 4).
- **License và riêng tư:** dữ liệu nội bộ của nhóm, chỉ dùng cho mục đích học tập. Ảnh lẻ tải từ web là ảnh minh họa biển báo. Đã rà 3 ảnh lỗi và video demo đưa lên repo: không có mặt người hay biển số xe nhận diện được. Dataset không commit lên repo, chỉ ghi link Roboflow.

## 3. Model và train
- **Bài toán:** object detection, 5 class.
- **Model:** `yolo26n.pt` (Ultralytics 8.4.225, 2,39M tham số, 5,4 GFLOPs), fine-tune từ weights COCO. Chọn bản **n** vì app cần chạy realtime trên video dashcam (khoảng 4–5 ms/ảnh trên T4).
- **Cấu hình:** `epochs=40, imgsz=640, batch=32, seed=0, patience=10`, dùng augmentation mặc định của Ultralytics. Version Roboflow export không thêm augmentation để không nhân bản ảnh.
- **Nơi train:** Kaggle, GPU Tesla T4, khoảng 25 phút. Notebook: `src/train.ipynb`.
- **Log:** `docs/train-log.csv` (results.csv), `docs/train_curves.png`.
- **Kết quả `best.pt` trên val (ds04, 1.110 ảnh):** mAP50 = 0.902, mAP50-95 = 0.696. Theo từng class (P / R / mAP50): I 0.785 / 0.715 / 0.770 · P 0.942 / 0.918 / 0.959 · R 0.926 / 0.915 / 0.940 · S 0.867 / 0.888 / 0.860 · W 0.969 / 0.978 / 0.983.

## 4. Đo trung thực
Kết quả test: mAP50 = 0.600

- **Tập test:** 781 ảnh, 1.838 biển, lấy từ nguồn **ds00 + ds07**, không có trong train và val. Model `models/final.pt`, ngưỡng `models/conf.txt` = **0.25**. Test chỉ đo **một lần**, sau khi đã chốt model và ngưỡng. Log: `docs/test-metrics.txt`, `docs/test_*.png` (confusion matrix, PR curve).
- **Chọn ngưỡng trên val** (log `docs/val-threshold.txt`): tôi tự tính P/R tại đúng ngưỡng (ghép box cùng class, IoU ≥ 0.5). Không dùng P/R mà `model.val()` in ra, vì con số đó lấy tại điểm F1 tốt nhất chứ không phải tại ngưỡng app dùng. Ở conf 0.25, recall P = 0.937 và W = 0.981. So với conf 0.15: giảm 78 báo nhầm, đổi lại chỉ thêm 9 biển P bị bỏ sót. Lên 0.5 thì recall P tụt xuống 0.908.
- **P/R tại conf 0.25 trên test:**

| Nhóm | TP | FP | FN | Precision | Recall | Val recall |
|---|---:|---:|---:|---:|---:|---:|
| **P (cấm)** | 890 | 92 | 121 | 0.906 | **0.880** ✅ | 0.937 |
| **W (nguy hiểm)** | 156 | 29 | 45 | 0.843 | **0.776** ⚠️ | 0.981 |
| S (phụ) | 104 | 108 | 33 | 0.491 | 0.759 | 0.900 |
| I (chỉ dẫn) | 59 | 201 | 109 | 0.227 | 0.351 | 0.733 |
| R (hiệu lệnh) | 60 | 54 | 261 | 0.526 | 0.187 | 0.931 |

mAP50-95 = 0.414. mAP50 từng nhóm: I = 0.246, P = 0.915, R = 0.386, S = 0.622, W = 0.832.

- **Đọc kết quả:** mục tiêu **đạt với biển cấm** (recall 0.880) và **gần đạt với biển nguy hiểm** (0.776 < 0.8). Từ val sang test, mAP50 giảm từ 0.902 xuống 0.600: model bị **domain shift** khi gặp nguồn mới, nặng nhất ở nhóm R và I. Nếu giữ split ngẫu nhiên gốc của Roboflow, con số sẽ cao giả tạo và che mất vấn đề này.
- **Thống kê lỗi trên test** (`docs/test-errors.txt`): biển R bị đoán thành I **136 lần** (nằm trong 261 biển R bị bỏ sót), R bỏ sót hẳn khoảng 125 lần, P bỏ sót 121, I bỏ sót 109. Báo nhầm nhiều nhất ở S (88) và P (86).
- **Ba lỗi thật** (ảnh: bên trái là nhãn thật, bên phải là dự đoán, khung vàng là lỗi):
  1. `docs/errors/loi1_R_nham_I.jpg` (ds07_033563): ba biển R bị đoán thành I với conf 0.78–0.82. R (tròn) và I (chữ nhật) cùng nền xanh dương. Khi biển nhỏ, model gần như chỉ dựa vào màu. <!-- TODO: mở ảnh, ghi rõ là lỗi model hay nhãn gốc không thống nhất --> Cách sửa: thêm ảnh R từ nhiều nguồn, soát lại quy ước gán nhãn R/I giữa các nguồn.
  2. `docs/errors/loi2_bo_sot_xa.jpg` (ds07_033732): bỏ sót 9 biển (P, R, I) trong một cụm biển ở xa. Ở `imgsz=640`, các biển này chỉ còn vài pixel. Cách sửa: train và suy luận với `imgsz=960–1280`, hoặc cắt ảnh thành tile.
  3. `docs/errors/loi3_bo_sot_P.jpg` (ds00_000335): biển I bị đoán thành R (conf 0.85), đồng thời **bỏ sót 4 biển cấm P**. Đây là lỗi nguy hiểm nhất với app vì tài xế sẽ không được cảnh báo. <!-- TODO: mô tả điều kiện ảnh: xa / ngược sáng / bị che -->
![Lỗi 1](docs/errors/loi1_R_nham_I.jpg)
![Lỗi 2](docs/errors/loi2_bo_sot_xa.jpg)
![Lỗi 3](docs/errors/loi3_bo_sot_P.jpg)

- **Giới hạn của phép đo:** test chỉ có 2 nguồn (ds00, ds07). Nhóm W chỉ có 201 box và S chỉ 137 box nên khoảng tin cậy rộng. Recall tính theo từng box trên ảnh tĩnh, trong khi app trên video xác nhận biển qua nhiều frame, nên recall theo "lần gặp biển" có thể cao hơn. Phần này chưa được đo.

## 5. App
`src/app.py` (Gradio + chế độ dòng lệnh). App biến box của model thành quyết định cho tài xế:
- Mỗi frame, model phát hiện biển với conf ≥ 0.25. Một nhóm biển chỉ được **xác nhận khi thấy N = 3 frame liên tiếp** và **tắt khi M = 5 frame liên tiếp không thấy**. Nhờ vậy cảnh báo không chớp theo từng frame, và báo nhầm lẻ tẻ một frame bị lọc bỏ.
- Nhóm **P và W** hiện dòng **CẢNH BÁO** trên đầu khung hình. R, I, S chỉ hiện thông tin.
- Cuối video, app thống kê **số lần gặp mỗi nhóm biển** và **dòng thời gian các cảnh báo** (giây thứ mấy gặp biển cấm hoặc nguy hiểm).
- Tab Ảnh: kết luận ảnh có biển cấm hoặc nguy hiểm không, kèm số lượng từng nhóm.

Demo: docs/demo/demo.mp4

## 6. Thử nghiệm thêm (tuỳ chọn)
Chưa làm thử nghiệm cải tiến có so sánh. Thay đổi đáng kể duy nhất là chuyển từ split ngẫu nhiên của Roboflow sang **split theo nguồn**. Hai cách chia này không so sánh trực tiếp được vì tập đo khác nhau, nhưng chính việc đổi sang chia theo nguồn mới làm lộ ra domain shift ở nhóm R và I.

## 7. Hạn chế và bước tiếp
- **Nơi app sẽ hỏng ngoài đời:** biển hiệu lệnh R dễ bị nhầm thành biển chỉ dẫn I. Cụm biển ở xa, đêm, mưa, ngược sáng làm tăng bỏ sót. Biển bị cây che hoặc biển bạc màu cũng khó. Biển phụ S và bảng quảng cáo gây báo nhầm. Mỗi nguồn ảnh mới có thể làm hiệu năng giảm mạnh như từ val sang test.
- **Nếu có thêm một tuần:** (1) soát lại quy ước nhãn R/I giữa các nguồn; (2) thu thêm biển R và I từ nhiều tuyến đường; (3) thử `imgsz=960` và model `yolo26s`, so trên cùng val; (4) đo recall theo "lần gặp biển" trên video có nhãn theo thời gian; (5) ghép lại phần phân loại mã biển chi tiết và giải thích QCVN 41 của SignGuard.

## 8. Cách chạy lại
```bash
# Cài (Python >= 3.10; Windows nên dùng venv ngoài repo, xem README)
pip install -r requirements.txt

# Train + chọn ngưỡng + đo test: mở src/train.ipynb trên Kaggle (GPU T4, Internet On)
#   - thêm Kaggle Secret ROBOFLOW_API_KEY_SIGN (key Roboflow của workspace daohuys-workspace)
#   - Run All: tải sign-group v5 -> chia lại theo nguồn (test=ds00+ds07, valid=ds04)
#     -> train yolo26n 40 epoch -> chọn ngưỡng trên val -> đo test 1 lần -> xuất ảnh lỗi

# Chạy app (giao diện web)
python src/app.py

# Chạy app không giao diện để tạo demo
python src/app.py --video duong_dan_video.mp4 --out docs/demo/demo.mp4
```
- Trọng số: `models/final.pt`. Ngưỡng: `models/conf.txt` (0.25).
- Log: `docs/train-log.csv`, `docs/val-threshold.txt`, `docs/test-metrics.txt`, `docs/test-errors.txt`.
- Dữ liệu: Roboflow `daohuys-workspace/sign-group` version 5 (nội bộ nhóm, xin quyền truy cập qua tác giả).