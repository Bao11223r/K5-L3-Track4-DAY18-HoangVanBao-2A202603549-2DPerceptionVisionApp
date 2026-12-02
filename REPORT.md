# KitCheck · Kiểm tra bộ linh kiện bằng ảnh

## 1. Ý tưởng

KitCheck hỗ trợ người soạn bộ ốc vít tại bàn đóng gói. Từ một ảnh chụp thẳng xuống khay sáu ô, app đếm linh kiện và quyết định có thể chuyển khay sang bước đóng gói hay cần chỉnh lại hoặc kiểm tra bằng tay. Một bộ chuẩn gồm **2 vít, 2 vòng đệm, 1 đai ốc và 1 ô trống**, với thứ tự linh kiện bất kỳ.

Mục tiêu trên tập test là quyết định tự động đúng ít nhất **90% số khay** và duyệt nhầm **0 khay sai định lượng**. Khay chuyển kiểm tra tay được tính là một ca chưa quyết định đúng tự động.

## 2. Dữ liệu (data card)

Toàn bộ ảnh RGB 384 × 256 được vẽ bằng chương trình sinh dữ liệu của bài lab. Mỗi nguồn mô phỏng một thiết lập chụp riêng, có màu và bề mặt khay, màu kim loại, hướng sáng và biến thể linh kiện riêng. Trong từng thiết lập, vị trí, góc xoay, kích thước và màu linh kiện thay đổi theo seed gốc `182026`. Trình sinh lưu nhãn trong cùng lượt đặt linh kiện vào sáu ô, theo thứ tự từ trái sang phải và từ trên xuống dưới.

| Tập | Nguồn | Số ảnh | Ô trống | Vòng đệm | Đai ốc | Vít |
|---|---:|---:|---:|---:|---:|---:|
| Train | 8 | 80 | 112 | 136 | 104 | 128 |
| Validation | 3 | 24 | 30 | 45 | 30 | 39 |
| Test | 3 | 24 | 30 | 45 | 30 | 39 |

Mỗi nguồn thuộc đúng một tập. Các nguồn có một số công thức số lượng giống nhau để tạo khay đủ, thiếu và thừa linh kiện, rồi xáo thứ tự từng khay. Mô hình học trên ảnh từng ô. Các ảnh test chỉ được sinh sau khi lưu trọng số và ngưỡng đã chốt bằng validation. Quyền sử dụng ảnh tổng hợp và nhãn của bài lab theo **CC0-1.0**. Bộ dữ liệu chỉ chứa hình vẽ khay và linh kiện. [Trình sinh và cấu hình nguồn](src/dataset.py) · [Manifest và nhãn](dataset/manifest.csv)

Mình xem từng ảnh test và ghi lại sáu lớp từ ảnh trước khi đối chiếu với manifest. Cả 144 nhãn của 24 ảnh đều khớp. Kiểm tra SHA-256 của ảnh cũng xác nhận 128 tệp khác nhau. [Bảng rà nhãn test](docs/label-audit.csv)

## 3. Model và train

Mỗi ô là một bài toán phân loại bốn lớp. Chương trình bỏ viền 12 px quanh ô, thu về ảnh 48 × 48 và rút 54 đặc trưng hình dạng. Các đặc trưng mô tả độ tương phản với nền, độ thuôn dài, mật độ điểm ảnh và hướng biên theo khoảng cách tới tâm. Chúng giúp phân biệt vít dài với nhóm vòng tròn, và phân biệt vòng đệm với đai ốc theo vành và các cạnh.

Mô hình là hồi quy logistic đa lớp. Các đặc trưng được chuẩn hóa bằng thống kê của train. Trọng số khởi tạo từ 0 và học trên 480 ô train bằng Adam full-batch, 120 epoch, learning rate `0.01` và hệ số L2 `0.002`. Trên CPU Windows, lượt trích đặc trưng, train ba cấu hình và chọn ngưỡng mất **44,24 giây**. Cấu hình được chọn đạt accuracy từng ô **98,13% trên train** và **89,58% trên validation**. [Log train](docs/train-log.csv) · [Mã mô hình](src/model.py) · [Mã train](src/train.py)

Chương trình xét ngưỡng từ `0.35` đến `0.95` theo bước `0.05` trên validation. Thứ tự ưu tiên là ít duyệt nhầm nhất, rồi chi phí thấp nhất với một ca từ chối nhầm bằng hai ca kiểm tra tay. Khi bằng nhau, ưu tiên accuracy từng ô cao hơn, cross-entropy thấp hơn rồi ngưỡng cao hơn. Cấu hình cuối dùng ngưỡng **0,45**. [Log chọn cấu hình](docs/validation.json) · [Trọng số đã chốt](models/final.npz)

## 4. Đo trung thực

Kết quả test: Kit Decision Accuracy = 0.791667

Với ngưỡng `0.45`, app quyết định đúng **19/24 khay (79,17%)** từ ba nguồn giữ riêng. Có **2/18 khay sai định lượng bị duyệt nhầm**, **2/6 khay đủ bị từ chối nhầm** và **1/24 khay** chuyển kiểm tra tay. Mô hình dự đoán đúng **131/144 ô (90,97%)** trước khi áp ngưỡng. Sau khi áp ngưỡng, **130/143 ô đã xác nhận (90,91%)** có nhãn đúng. Kết quả ở mức khay chưa đạt mục tiêu 90% và 0 lượt duyệt nhầm. [Log và ma trận nhầm lẫn](docs/test-metrics.txt) · [Dự đoán từng ô](docs/test-predictions.csv)

Sai lớp tập trung ở hai chiều giữa vòng đệm và đai ốc. Một lỗi có thể làm thay đổi quyết định khi số lượng dự đoán tình cờ khớp định mức.

1. **Duyệt nhầm khay `linen-fiber/board-03`.** Ô 4 chứa đai ốc có vành tròn, bị đọc thành vòng đệm với điểm 52,6%. Vành ngoài tròn và màu gần giống mặt khay có thể làm yếu dấu hiệu cạnh lục giác. Khay thật có 1 vòng đệm và 2 đai ốc. App đổi một đai ốc thành vòng đệm nên tưởng khay đủ.

   ![Khay linen-fiber 03 bị duyệt nhầm vì ô 4](docs/demo/04-false-approval.png)

2. **Duyệt nhầm khay `teal-rubber/board-03`.** Ô 5 là đai ốc lục giác, bị đọc thành vòng đệm với điểm 57,7%. Lỗ tròn lớn và vành sáng ở ô này giống vòng đệm. Nhầm một ô làm số đai ốc giảm từ 2 xuống 1 và số vòng đệm tăng từ 1 lên 2.

   ![Khay teal-rubber 03 bị duyệt nhầm vì ô 5](docs/errors/teal-false-approval.png)

3. **Từ chối nhầm khay `teal-rubber/board-01`.** Ô 3 là vòng đệm xẻ nhỏ, bị đọc thành đai ốc với điểm 90,8%. Khe xẻ nhỏ có thể mất nét khi thu ảnh về 48 × 48. App báo thiếu một vòng đệm và thừa một đai ốc dù khay đã đủ.

   ![Khay teal-rubber 01 bị từ chối nhầm vì ô 3](docs/errors/teal-false-rejection.png)

Ở `linen-fiber/board-01`, ô 6 là đai ốc có vành bị nhầm với vòng đệm ở điểm 58,0%, làm khay đủ bị từ chối. Ở `linen-fiber/board-04`, ô 1 được dự đoán đúng là đai ốc nhưng điểm 37,7% khiến app yêu cầu kiểm tra tay. Khay này thực sự dư một đai ốc. [Ảnh ca từ chối](docs/errors/linen-false-rejection.png) · [Ảnh ca kiểm tra tay](docs/errors/linen-manual-review.png)

## 5. App

App dòng lệnh đọc ảnh khay cố định 3 cột × 2 hàng. App phân loại từng ô, in nhãn và độ tin cậy, rồi so sánh số lượng đã xác nhận với định mức. Nếu có ô dưới ngưỡng, app đánh dấu vị trí để người dùng kiểm tra tay. Khi cả sáu ô đạt ngưỡng, app xác nhận khay đủ hoặc báo thiếu và thừa theo loại. Tùy chọn `--output` tạo ảnh có chú thích để lưu lại kết quả kiểm tra. [Mã app](src/app.py)

Demo từ checkpoint đã chốt, gồm ba ca validation và một ca duyệt nhầm trên test.

- Khay đủ 2 vít, 2 vòng đệm, 1 đai ốc và 1 ô trống. [Khay đủ](docs/demo/01-kit-complete.png)
- Khay thiếu 1 vít và có thêm 1 ô trống. [Khay thiếu vít](docs/demo/02-missing-screw.png)
- Khay thừa 1 đai ốc nên không còn ô trống. [Khay thừa đai ốc](docs/demo/03-adjust-quantities.png)
- Khay thiếu vòng đệm và dư đai ốc bị duyệt nhầm. [Khay duyệt nhầm](docs/demo/04-false-approval.png)

## 6. Thử nghiệm thêm (tuỳ chọn)

Ba cấu hình dùng chung train, validation, thuật toán, số epoch và quy tắc chọn ngưỡng. Mỗi cấu hình thay cách biểu diễn ảnh. Với đặc trưng phụ thuộc hướng, chương trình dùng bốn góc xoay cách nhau 90° và lấy trung bình xác suất. Tất cả số trong bảng đo trên cùng 24 ảnh validation.

| Đặc trưng | Ngưỡng | Accuracy từng ô | Khay quyết định đúng | Duyệt nhầm | Từ chối nhầm | Kiểm tra tay |
|---|---:|---:|---:|---:|---:|---:|
| Cường độ xám | 0,35 | 31,94% | 8/24 | 0 | 1 | 15 |
| Cường độ xám + HOG + hình dạng | 0,60 | 84,72% | 11/24 | 0 | 2 | 11 |
| Hình dạng | **0,45** | **89,58%** | **20/24** | **0** | **4** | **0** |

Đặc trưng hình dạng cho 20 quyết định tự động đúng và giảm số ca phải kiểm tra tay trên validation. Cấu hình này có bốn khay đủ bị từ chối nhầm. Tập test dùng để đo cấu hình đã chọn. [Bảng các ngưỡng](docs/validation.json)

## 7. Hạn chế và bước tiếp

Phép đo chỉ dùng 24 ảnh của ba thiết lập tổng hợp. Ngoài đời, góc chụp nghiêng làm lệch lưới, kim loại có thể lóa sáng, và mỗi ô có thể chứa nhiều vật hoặc vật bị che. App giả định khay được căn theo lưới và mỗi ô chứa tối đa một linh kiện thuộc các loại đã biết. Điểm softmax cao cũng có thể xuất hiện với ảnh ngoài phân phối.

Nếu có thêm một tuần, mình sẽ chụp khay thật theo nhiều ca sáng và nhiều mẫu linh kiện, gán nhãn hai lượt, rồi giữ riêng một buổi chụp để đo. Bước tiếp theo là căn lưới từ các góc khay và đo riêng các ca nhiều vật trong cùng ô.

## 8. Cách chạy lại

Chạy từ thư mục chứa `REPORT.md` với Python 3.11 trở lên. Lab đã chạy trên Windows với Python 3.12.14, NumPy 2.3.5 và Pillow 13.0.0. Ảnh, nhãn, trọng số và log đều có trong thư mục dự án.

```sh
python -m pip install -r requirements.txt
python -m src.app dataset/val/navy-polymer/board-06.png --output runs/kit-check.png
python verify.py
```

Để tái tạo bài làm, sinh train và validation, train mô hình, rồi sinh và đo tập test. Dùng thư mục `runs/` để giữ bản kết quả nộp trong `models/` và `docs/` khi chạy lại. Trọng số `.npz` lưu cả ngưỡng và thứ tự lớp.

```sh
python -m src.dataset --splits train val
python -m src.train --model runs/final.npz --log runs/train-log.csv --validation runs/validation.json
python -m src.dataset --splits test
python -m src.evaluate --model runs/final.npz --metrics runs/test-metrics.txt --predictions runs/test-predictions.csv --error-dir runs/test-errors
python -m src.app dataset/val/navy-polymer/board-06.png --model runs/final.npz --output runs/kit-check-retrained.png
```

Lượt train kiểm tra trên máy lab tạo lại đúng trọng số và log train theo SHA-256. Có thể đo lại trọng số của bài bằng `python -m src.evaluate --metrics runs/test-metrics.txt --predictions runs/test-predictions.csv`. [Trọng số đã chốt](models/final.npz) · [Phụ thuộc](requirements.txt)
