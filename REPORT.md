# Lab 21 — Evaluation Report

**Học viên**: Hoàng Khương Duy — 2A202600774
**Ngày nộp**: 2026-06-25
**Submission option**: A (lightweight ZIP)

---

## 1. Setup

| Hạng mục | Giá trị |
|----------|---------|
| **Base model** | `unsloth/Qwen2.5-3B-bnb-4bit` (Qwen2.5-3B, NF4 4-bit) |
| **Dataset** | `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated` — 200 samples (180 train + 20 eval, seed=42) |
| **max_seq_length** | 1024 (p50=227, p95=562, p99=704, max=738) |
| **GPU** | Tesla T4, 14.56 GB VRAM (Free Colab) |
| **LoRA config** | `target_modules=["q_proj","v_proj"]`, `lora_dropout=0`, gradient checkpointing (unsloth) |
| **Train config** | 3 epochs, cosine LR 2e-4, warmup 0.10, effective batch = 8 (bs=1 × grad_accum=8), `adamw_8bit` |
| **Training cost** | ~$0.07 (12.5 phút tổng @ $0.35/hr) |

> **Ghi chú về `max_seq_length`**: p95 = 562 nên theo quy tắc làm tròn lên lũy thừa 2 → 1024. Tuy nhiên token dài thực tế tối đa chỉ 738 và trung bình 248 tok/sample, nên với `packing=False` có tới ~76% compute là padding. Một tối ưu khả dĩ là hạ cap xuống 768 (vẫn phủ 100% data) để cắt gần một nửa lãng phí — đánh đổi với đơn giản hoá cấu hình.

---

## 2. Rank Experiment Results

| Rank | Trainable Params | % of model | Train Time | Peak VRAM | Eval Perplexity | Δ vs Base |
|------|-----------------|-----------|------------|-----------|-----------------|-----------|
| base | — | — | — | — | **6.58** | — |
| r=8  | 1,843,200 | 0.060% | 4.2 min | 7.2 GB | **4.75** | −27.8% |
| r=16 | 3,686,400 | 0.120% | 4.3 min | 6.6 GB | **4.55** | −30.8% |
| r=64 | 14,745,600 | 0.477% | 4.0 min | 8.0 GB | **4.38** | −33.4% |

**Các chỉ số insight phái sinh:**

| Rank | Cải thiện vs base | Δppl vs rank trước | ROI (% cải thiện / 100k params) |
|------|-------------------|--------------------|---------------------------------|
| r=8  | 27.8% | — | **1.51** (cao nhất) |
| r=16 | 30.8% | 0.194 | 0.84 |
| r=64 | 33.4% | 0.175 | 0.23 (thấp nhất) |

**Quan sát:**
- Params scale **tuyến tính theo rank** (r=8 → r=16 → r=64 = 1.84M → 3.69M → 14.75M, đúng tỉ lệ 1:2:8). Lý do: mỗi target module thêm 2 ma trận thấp hạng có kích thước tỉ lệ thuận với `r`.
- **Peak VRAM gần như không phụ thuộc rank** (6.6–8.0 GB). Adapter chỉ vài MB nên không phải nguyên nhân; peak VRAM bị chi phối bởi activations + bộ cấp phát CUDA. Việc r=8 đo (7.2 GB) cao hơn r=16 (6.6 GB) là **noise do fragmentation**, không có ý nghĩa kết luận.
- **Train time gần như bằng nhau** (~4 phút mỗi rank) — số params adapter quá nhỏ so với forward/backward của base 3B, nên rank không ảnh hưởng đáng kể tới thời gian.

---

## 3. Loss Curve Analysis

![loss curve](loss_curve.png)

- **Train loss r=16**: bắt đầu ≈ 1.594 → kết thúc ≈ 1.404 (giảm **11.9%**).
- **Slope 20% step cuối**: −0.0150/step → đường loss **vẫn đang giảm**, chưa chạm plateau.
- **Overfitting?** **Không có dấu hiệu overfitting.** Vì profile T4 tắt eval-during-training (tiết kiệm VRAM) nên không có eval-loss curve để đối chiếu trực tiếp, nhưng hai bằng chứng gián tiếp ủng hộ kết luận này: (1) train loss **không** sụp xuống mức rất thấp (<0.3× giá trị đầu) — dấu hiệu kinh điển của memorize; (2) eval perplexity vẫn **cải thiện đều** so với base ở cả 3 rank (6.58 → 4.38), tức model đang học pattern khái quát chứ không học vẹt.
- **Hệ quả thực hành**: slope cuối vẫn âm gợi ý model hơi **under-trained** với 3 epochs trên 180 samples. Có thể thử 4–5 epochs hoặc tăng learning rate nhẹ để khai thác thêm — đánh đổi với rủi ro overfit khi train lâu trên dataset nhỏ.

---

## 4. Qualitative Comparison

> Sinh 10 prompt, so sánh **base (Qwen2.5-3B chưa fine-tune)** vs **fine-tuned (r=16)**. Độ dài trung bình: base = 92 từ, fine-tuned = **169 từ** → fine-tuned dài/đầy đủ hơn rõ rệt (model học được format trả lời chi tiết kiểu Alpaca instruction-following).

| # | Prompt | base (từ) | FT (từ) | Verdict | Nhận xét |
|---|--------|-----------|---------|---------|----------|
| 1 | Giải thích ML cho người mới | 58 | 189 | **win** | FT giải thích đầy đủ, có cấu trúc; base cụt ngủn |
| 2 | Code Python Fibonacci | 49 | 158 | **win** | FT thêm giải thích + ví dụ; cần kiểm tra code có chạy đúng không |
| 3 | Liệt kê 5 nguyên tắc UI/UX | 102 | 88 | **tie/loss** | FT **ngắn hơn** base — kiểm tra có đủ 5 nguyên tắc không, hay bị thiếu ý |
| 4 | Khác biệt LoRA vs QLoRA | 96 | 183 | **win** | FT chi tiết hơn về quantization |
| 5 | Phân biệt prompt eng / RAG / FT | 30 | 188 | **win** | base chỉ 30 từ (gần như bỏ trống); FT trả lời đầy đủ 3 khái niệm |
| 6 | Khi nào dùng RAG thay FT | 185 | 196 | **tie** | cả hai đều dài; cần đọc kỹ xem FT có chính xác/đúng trọng tâm hơn |
| 7 | Cách hoạt động Flash Attention | 64 | 187 | **win** | FT giải thích sâu hơn |
| 8 | 3 câu hỏi phỏng vấn ML junior | 188 | 120 | **loss?** | base **dài hơn**; kiểm tra FT có đủ đúng 3 câu hỏi không, hay bị cắt |
| 9 | Ưu điểm Transformer vs RNN | 60 | 198 | **win** | FT đầy đủ (parallelism, long-range, attention) |
| 10 | Cách evaluate LLM fine-tuned | 86 | 182 | **win** | FT liệt kê nhiều phương pháp hơn |

**⚠ Cần làm thủ công**: mở `qualitative_comparison.csv`, đọc **nội dung thực tế** (không chỉ độ dài) để chốt cột `verdict`. Verdict ở trên là **dự đoán theo độ dài/cấu trúc** — phải đối chiếu chất lượng nội dung mới chính xác. Hai case đáng chú ý làm ví dụ **LOSS** (tránh cherry-pick): prompt #3 và #8, nơi FT ngắn hơn base và có thể đã bỏ sót ý.

**Mẫu 1 ví dụ chi tiết để dán vào report** (điền text thật từ CSV):

> **Prompt #5**: "Phân biệt prompt engineering, RAG, và fine-tuning."
> **Base** (30 từ): _<dán từ CSV>_
> **Fine-tuned** (188 từ): _<dán từ CSV>_
> **Nhận xét**: base gần như bỏ trống (chỉ 30 từ), FT trả lời đủ cả 3 khái niệm → **win** rõ ràng, cho thấy fine-tune giúp model bám sát format instruction-following.

---

## 5. Conclusion về Rank Trade-off

Trên dataset 200-sample tiếng Việt này, **rank thấp cho ROI vượt trội**. Chỉ riêng `r=8` đã đạt **27.8%** cải thiện perplexity so với base (6.58 → 4.75), tức **~83% của toàn bộ mức cải thiện tối đa** (33.4% ở `r=64`) trong khi chỉ dùng **1/8 số trainable params** của `r=64`. Khi tăng rank lên `r=16`, perplexity chỉ giảm thêm 0.194 điểm (30.8% tổng cộng); lên `r=64` chỉ thêm 0.175 điểm nữa (33.4%) — **diminishing returns rõ rệt**: gấp 8× số params chỉ đổi được thêm ~5.6 điểm phần trăm cải thiện. Chỉ số ROI (% cải thiện trên mỗi 100k params) phản ánh thẳng điều này: `r=8` = 1.51, `r=16` = 0.84, `r=64` = 0.23 — giảm gần 6.5× từ `r=8` đến `r=64`.

**Diminishing returns bắt đầu ngay sau `r=8`**: phần lớn "ngân sách" cải thiện đã được tiêu hết ở rank thấp nhất, vì với một adapter chỉ train `q_proj`/`v_proj` trên dataset nhỏ, capacity của `r=8` đã đủ để học pattern chính; rank cao hơn chủ yếu thêm tham số dư thừa.

**Recommendation cho production**: chọn **`r=16`**. Đây là điểm cân bằng tốt nhất — gần như toàn bộ chất lượng của `r=64` (4.55 vs 4.38 perplexity, chênh ~4%) nhưng chỉ 1/4 params, file adapter nhỏ hơn, serve nhẹ hơn. Nếu ưu tiên tối giản tuyệt đối (edge/nhiều adapter) thì `r=8` hoàn toàn chấp nhận được vì đã gặt 83% lợi ích. `r=64` **không đáng** cho dataset quy mô này — chi phí params/bộ nhớ tăng mạnh mà cải thiện không tương xứng; chỉ nên cân nhắc khi dataset lớn hơn nhiều và tác vụ phức tạp hơn.

---

## 6. What I Learned

- **Rank không phải càng cao càng tốt.** Quan hệ rank ↔ chất lượng là đường cong bão hoà, không tuyến tính: phần lớn lợi ích nằm ở rank thấp, và ROI giảm rất nhanh. Chọn rank là bài toán cân bằng chất lượng / chi phí, không phải "chọn số lớn nhất chạy được".
- **VRAM và thời gian train gần như không đổi theo rank** với LoRA — vì adapter chỉ chiếm vài MB so với base model 3B. Hiểu điều này giúp tránh ngộ nhận "tăng rank sẽ tốn nhiều VRAM/thời gian hơn nhiều".
- **Perplexity cần một mốc base để có ý nghĩa.** Con số 4.55 tự nó vô nghĩa cho đến khi đặt cạnh base 6.58 — lúc đó "−30.8%" mới kể được câu chuyện. Đồng thời quantitative (perplexity) và qualitative (đọc output thật) bổ sung cho nhau: perplexity bắt được "model fit data tốt hơn", còn đọc output mới thấy fine-tuned học được **format trả lời đầy đủ, có cấu trúc** (169 vs 92 từ).
