# ecovideo-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**phân bổ compute model lớn theo ba chiều bước khử nhiễu × đoạn thời
gian × vùng không gian** trong video diffusion hợp tác model lớn/nhỏ —
lấy cảm hứng từ paper *EcoVideo++: Characterizing and Exploiting
Tri-dimensional Capability Boundaries for Collaborative Video Diffusion*
(arXiv:2612.41193, nộp 24/12/2026, https://arxiv.org/abs/2612.41193).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập Wan2.1/Wan2.2/CogVideoX, VBench, hay số speedup
> 2,29–2,93 lần và VBench thấp hơn 0,0015–0,0027 của tác giả. Lab tự
> hình thức hoá câu hỏi ở quy mô nhỏ nhất giải được exact: **chênh lệch
> năng lực lớn/nhỏ nằm ở chiều nào, phân bổ theo ba chiều thắng phân bổ
> theo bước bao nhiêu, và biên hợp nhất (seam) ăn mất bao nhiêu?**

## Mô hình

- **Lưới:** 4 bước × 3 đoạn × 4 vùng = 48 ô. Gain tinh chỉnh một ô bằng
  model lớn = tích profile ba chiều (bước giữa khó nhất, đoạn giữa khó
  nhất, một vùng bận chiếm phần lớn) nhân tương tác: chủ thể di chuyển
  làm vùng == đoạn khó gấp đôi, bước khó nhất khuếch đại vùng bận thêm
  3/2. Tương tác là phần phân bổ từng chiều riêng lẻ không nhìn thấy.
- **Chi phí:** vùng giữ số token khác nhau (16/8/4/4); model nhỏ tốn
  1/8, model lớn tốn 1 mỗi token. Chỉ model nhỏ: 48; chỉ model lớn:
  384; tinh chỉnh mọi ô tốn thêm 336.
- **Chiến lược:** `step_uniform` (cả bước cho model lớn — cách cũ),
  `greedy_gain`, `greedy_density`, `hierarchical` (chia ngân sách tỉ lệ
  bước → đoạn → vùng), `dp` (knapsack tối ưu exact), `dp_seam` (tối ưu
  exact kể cả phạt seam, DP theo mặt nạ vùng).
- **Seam:** cặp ô kề nhau trong video đầu ra (không gian, hoặc cùng
  vùng ở đoạn kề) mà chỉ một phía được tinh chỉnh là biên hợp nhất;
  mỗi seam trừ một lượng gain. Khác bước khử nhiễu không tạo seam.

## Phát hiện chính (hiệu chuẩn mặc định, exact)

- **Chênh lệch năng lực sống chủ yếu ở không gian, rồi mới tới bước:**
  vùng bận nhất giữ 55,4% tổng gain, bước khó nhất 45,5%, đoạn khó
  nhất chỉ 43,2%. Phân rã phương sai: vùng 45,2%, tương tác 29,4%,
  bước 22,0%, đoạn 3,4%. Phân bổ chỉ theo bước bỏ qua hai chiều mang
  ~3/4 phương sai.
- **Gain tập trung mạnh:** 4/48 ô giữ 34,4% gain, 8 ô giữ 53,3%, nửa
  lưới giữ 86,9% — đây là lý do phân bổ chọn lọc có đất sống.
- **Phân bổ theo bước đói ở ngân sách nhỏ và lãng phí ở ngân sách
  vừa:** một lớp bước tốn 84 nên ngân sách 35/70 step-uniform tinh
  chỉnh được *không ô nào* (gain 0 so DP 4,00/7,03); ngân sách 140 nó
  đạt 6,78 so DP 10,50 vì đốt compute vào vùng yên của bước khó.
- **Chia ngân sách tỉ lệ theo phân cấp là khoản chi tệ:** hierarchical
  thắng 0/40 ô census và thua cả greedy-density ở mọi ngân sách —
  chia tỉ lệ theo gain trung bình không bằng cân bằng gain biên; trần
  từng lát cắt khoá ngân sách ở nơi gain biên đã thấp.
- **Speedup sụp khi đòi chất lượng gần trọn:** đạt 50% gain cần ngân
  sách thêm 77 (speedup 3,07 lần so chỉ model lớn), 75% gain còn 1,84
  lần, 90% còn 1,36 lần, 99% còn 1,05 lần. Đuôi gain đắt gấp nhiều lần
  phần đầu — con số speedup luôn phải kèm mức chất lượng giữ lại.
- **Seam là kẻ giết thầm lặng của phân bổ chọn lọc:** DP mù seam tạo 17
  biên hợp nhất; phạt seam 1/8 đã kéo gain 10,50 → 8,38, phạt 1/2 còn
  2,00 — thua cả step-uniform (6,78, không seam nào). DP biết seam giữ
  9,38 (seam 1/8, còn 4 biên) và 8,02 (seam 1/2, còn 3 biên, tinh
  chỉnh thêm ô rẻ để lấp biên). Census 40 ô ngân sách × seam:
  dp_seam thắng 21, step-uniform 7, greedy-density 6, greedy-gain 5,
  dp mù seam 1, hierarchical 0.
- **Ước lượng biên năng lực sai thì hối hận tăng theo lỗi:** lỗi nhân
  ±δ trên gain ước lượng gây regret 0,09 (δ=1/8), 0,22 (1/4), 0,75
  (1/2), 2,00 (3/4) ở ngân sách 140. Co ước lượng về trung bình *vùng*
  1/4–1/2 cứu một phần (δ=1/2: 9,75 → 9,91); co về trung bình *bước*
  làm tệ đi (9,66) — co theo chiều mang nhiều phương sai nhất, đừng co
  theo chiều quen tay.
- **Hợp nhất trơn chỉ đáng khi lỗi hai model ít tương quan:** lỗi nhỏ
  1, lỗi lớn 1/16 thì α\* = 16/17, MSE 0,0588 so 0,0625 khi lấy nguyên
  model lớn; tương quan lỗi ≥ 1/16 (bằng phương sai lỗi model lớn) thì
  α\* bão hoà tại 1 — dự đoán model nhỏ không còn thêm thông tin.
- **Chi phí điều phối theo ô lật thứ hạng:** overhead 1/4 gain/ô thì
  greedy-gain (ít ô, ô to) thắng greedy-density/DP (nhiều ô nhỏ)
  6,81 so 6,25, hierarchical sụp còn 4,36 vì chạm nhiều ô nhất.
- **Chủ thể dời vùng làm phân bổ cũ mất 0,61 gain** (8,39 so tối ưu lại
  9,00 ở ngân sách 140) — biên năng lực phải đo lại khi bố cục đổi,
  không đóng băng theo video mẫu.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test exact
python3 -m benchmarks.run               # 10 bảng benchmark
```

## English summary

Exact rational simulation of tri-dimensional (denoising step × temporal
segment × spatial region) large-model compute allocation for
collaborative video diffusion, inspired by EcoVideo++
(arXiv:2612.41193; abstract only — no Wan/CogVideoX/VBench reproduction).
On a 4×3×4 grid with exact knapsack and seam-aware subset DP: the
capability gap lives mostly in space (45% of variance) and interaction
(29%), step-only allocation starves at small budgets, proportional
hierarchical budget splitting wins 0/40 census cells, speedup collapses
from 3.07× at 50% gain share to 1.05× at 99%, fusion seams can make
seam-blind optimal allocation worse than uniform, and shrinking gain
estimates toward the region mean (not the step mean) repairs estimation
error. Standard library only; 25 exact tests, 10 benchmark tables.

## Giấy phép

MIT — xem `LICENSE`.
