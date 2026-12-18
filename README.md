# Cấu trúc thư mục đề án

```
DeAn_LoRA_PhongCachHoiHoa/
│
├── Báo cáo         # Báo cáo chính — văn bản, không kèm code thô
│
├── dataset/
│   ├── image/                     # 9 tác phẩm tự sáng tác 
│   │   ├── artwork_01.png
│   │   ├── artwork_01.txt      # File .txt caption tương ứng từng ảnh
│   │   ├── artwork_02.png
│   │   ├── artwork_02.txt
│   │   └── ...
│
├── src/
│   ├── train_lora_kaggle.ipynb         # lệnh huấn luyện (chạy trên Kaggle)
│   └── visualize_results.py         #trực quan hóa kết quả
│
├── results/
│   ├── lora_weights/
│   │   └── mystyle_lora.safetensors # File LoRA huấn luyện xong
│   │   └── ...
│   ├── samples/
│   │   ├── base_0.png ... base_N.png       # Ảnh từ base model gốc
│   │   └── lora_0.png ... lora_N.png       # Ảnh từ base và LoRA 
│   └── viisualize/
│       ├── loss_curve.png           # Đường cong loss khi train
│       └── comparison_grid.png      # Grid so sánh base vs LoRA
```
# Link Kaggle: https://www.kaggle.com/code/hungvi48/lora-train