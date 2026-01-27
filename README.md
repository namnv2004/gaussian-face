## Gaussian Face – Face Recognition from Gaussian Renderings

Dự án này tập trung vào **huấn luyện và đánh giá mô hình nhận diện khuôn mặt** trên dữ liệu được render từ Gaussian Splatting (RGB / normal / dual-channel).  
Các đặc trưng đầu vào (features) được sinh ra từ **2D Gaussian Splatting** kết hợp với các script hỗ trợ trong thư mục `utils`.

---

## 1. Cài đặt (ngắn gọn)

### 1.1. Yêu cầu hệ thống

- **Python**: 3.10+
- **GPU**: NVIDIA (khuyến nghị có CUDA)
- **PyTorch** và **torchvision**: phiên bản tương thích với CUDA/driver trên máy

### 1.2. Thiết lập môi trường Python

```bash
cd /home/nam/Project/gaussian-face

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

# Cài torch + torchvision phù hợp CUDA (ví dụ CUDA 12.x)
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
```

---

## 2. Dữ liệu cho Face Recognition

Dự án giả định bạn đã có **ảnh render từ Gaussian Splatting**, ví dụ:

- Ảnh **RGB** cho từng identity / view.
- Ảnh **normal map**.
- Hoặc thiết lập **dual-channel** (kết hợp RGB + normal).

Nguyên tắc tổ chức dữ liệu (khuyến nghị):

- Mỗi **identity** tương ứng với một class.
- Mỗi class chứa nhiều ảnh (đa góc nhìn, đa điều kiện chiếu sáng).
- Với dual-channel, bạn tự lựa chọn:
  - Hai thư mục riêng (RGB và normal) với cùng cấu trúc & naming, hoặc
  - Gộp kênh trực tiếp trong bước load dữ liệu bên trong notebook.

**Bước chuẩn bị dataset** được hiện thực **ngay trong notebook**, do đó README không ép buộc một layout thư mục cố định, mà cho phép bạn tùy biến theo pipeline của mình.

---

## 3. Huấn luyện – `train_regconization.ipynb`

### 3.1. Quy trình sử dụng

1. **Kích hoạt môi trường**

   ```bash
   cd /home/nam/Project/gaussian-face
   source .venv/bin/activate
   ```

2. **Mở notebook**

   ```bash
   jupyter notebook train_regconization.ipynb
   ```

3. **Cấu hình dữ liệu**

   Trong các cell xây dựng dataset/dataloader:

   - Thiết lập `train_dir`, `val_dir`, `test_dir` trỏ tới thư mục dataset của bạn.
   - Điều chỉnh logic đọc RGB / normal / dual-channel sao cho khớp với cấu trúc lưu trữ thực tế.

4. **Cấu hình mô hình và hyperparameters**

   - Chọn backbone (ví dụ: ResNet, tùy theo phần triển khai trong notebook).
   - Thiết lập các tham số huấn luyện: learning rate, batch size, số epoch, scheduler (nếu có).
   - Chọn loss function phù hợp (cosine, ArcFace, cross-entropy, …) theo pipeline mà bạn đang sử dụng.

5. **Huấn luyện mô hình**

   - Chạy tuần tự các cell trong notebook.
   - Trong quá trình huấn luyện, notebook sẽ:
     - Ghi nhận loss / accuracy trên tập train và validation.
     - Lưu checkpoint tốt nhất (ví dụ: `best_model.pth`).
     - Lưu log huấn luyện (ví dụ: `training_history.json` hoặc các file tương đương).

6. **Đánh giá và trực quan hóa**

   - Các cell cuối cùng thường:
     - Tính toán các chỉ số như ROC, AUC, top-k accuracy.
     - Vẽ các đường cong training/validation (loss, accuracy, …).
   - Bạn có thể bổ sung thêm cell để:
     - So sánh nhiều thiết lập khác nhau (RGB vs normal vs dual-channel).
     - Sinh thêm bảng/tổng hợp kết quả phục vụ báo cáo hoặc luận văn.

---

## 4. Ví dụ kết quả

Một cấu trúc kết quả tham khảo:

- `face_recognition_results_00/`
  - `rgb_model_optimized/`
  - `normal_model_optimized/`
  - `dual_model_optimized/`

Trong mỗi thư mục thường bao gồm:

- `best_model.pth` – checkpoint mô hình tốt nhất.
- `training_history.json` – log chi tiết quá trình huấn luyện.
- `test_results.json` – các chỉ số đánh giá trên tập test (ROC, AUC, accuracy, …).
- Các biểu đồ:
  - `*_roc_curve.png`
  - `*_topk_accuracy.png`
  - `*_training_curves.png`

Các kết quả này có thể được sử dụng như **baseline chuẩn** để so sánh các thí nghiệm mới (thay đổi backbone, kênh đầu vào, loss, v.v.).

---

## 5. Code chính

### 5.1. 2D Gaussian Splatting

- Thư mục `2d-gaussian-splatting/` chứa phần triển khai chính của **2D Gaussian Splatting**, được dùng để:
  - Render dữ liệu đầu vào cho bài toán face recognition (RGB, normal, dual-channel).
  - Thực thi huấn luyện và suy luận 2DGS thông qua CUDA extension và các script kèm theo.

> Khi cần chi tiết về cách chạy 2DGS (training, inference, cấu hình tham số), hãy tham khảo trực tiếp README hoặc các script bên trong thư mục `2d-gaussian-splatting/`.

### 5.2. Thư mục `utils/`

Thư mục `utils/` cung cấp các script hỗ trợ pipeline Gaussian Splatting và xử lý dữ liệu 3D:

- `utils/train_sfm_pipeline.sh`  
  Script pipeline SfM + Gaussian Splatting end-to-end, bao gồm bước chuẩn bị camera pose, mask và train 2DGS (phù hợp khi bạn cần tạo thêm dữ liệu render mới).

- `utils/SfM.py`  
  Wrapper cho COLMAP thông qua `pycolmap`, thực hiện Structure-from-Motion để ước lượng camera pose.

- `utils/face_masking.py`  
  Sinh face mask dựa trên MediaPipe, phục vụ việc cô lập vùng mặt trong ảnh đầu vào.

- `utils/binary_mask_converter.py`  
  Chuyển đổi binary mask từ định dạng EXR sang PNG để dễ dàng sử dụng trong các bước xử lý tiếp theo.

- `utils/smooth_mesh.py`  
  Thực hiện smoothing mesh sau khi trích xuất từ Gaussian Splatting, giúp bề mặt mô hình 3D mịn và ổn định hơn.

---

## 6. Cấu trúc liên quan (tối giản)

```text
gaussian-face/
├── 2d-gaussian-splatting/        # Code chính 2D Gaussian Splatting
├── utils/
│   ├── train_sfm_pipeline.sh
│   ├── SfM.py
│   ├── face_masking.py
│   ├── binary_mask_converter.py
│   ├── smooth_mesh.py
│   └── ...
├── face_recognition_results_00/
│   ├── rgb_model_optimized/
│   ├── normal_model_optimized/
│   └── dual_model_optimized/
├── train_regconization.ipynb     # Pipeline huấn luyện face recognition
├── requirements.txt
└── README.md                     # File này
```

---

## 7. Flow tóm tắt

- Render dữ liệu khuôn mặt bằng `2d-gaussian-splatting` + `utils` theo format bạn muốn.
- Tổ chức dataset cho face recognition (class = identity).
- Mở `train_regconization.ipynb`, chỉnh path + hyperparameters, chạy toàn bộ notebook để train & evaluate.

