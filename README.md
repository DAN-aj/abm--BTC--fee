# Mô phỏng ABM: Cạnh tranh phí giao dịch & thời gian xác nhận trên mạng Bitcoin

Dự án 4 file, bám sát đặc tả ODD (Chương 2): User Agent – Miner Agent – Mempool, 4 pha mỗi tick (Δt = 1 phút,
T = 1.440 phút), RBF theo 3 điều kiện (`F_mới = min(B, ⌈γ·F⌉)`, γ = 1,25), kiểm chứng H1, H2, H3.

| File            | Vai trò                                                                                              |
| --------------- | ---------------------------------------------------------------------------------------------------- |
| `simulation.py` | Lõi ABM + OOP (`UserAgent`, `MinerAgent`, `Mempool`, `BitcoinSimulator`), chỉ tiêu, thí nghiệm H1–H3 |
| `app.py`        | Dashboard Streamlit + Plotly (tiếng Việt)                                                            |
| `test_sim.py`   | Unit test (`unittest`, chạy được bằng `pytest`)                                                      |
| `README.md`     | Hướng dẫn này                                                                                        |

## 1. Cài đặt (Windows / macOS / Linux, Python ≥ 3.9)

```bash
python3 -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
```

Tạo file `requirements.txt` với nội dung:

```text
numpy>=1.24
pandas>=2.0
plotly>=5.18
streamlit>=1.32
scipy>=1.10
pytest>=7.4
```

Rồi cài:

```bash
pip install -r requirements.txt
```

(`scipy` chỉ dùng để tính giá trị t tới hạn; không có vẫn chạy được nhờ bảng dự phòng.)

## 2. Chạy dashboard

```bash
streamlit run app.py
```

1. Bấm preset **H1 / H2 / H3** ở thanh bên (nạp đúng Bảng 2.4c) hoặc chọn "Chạy đơn (tuỳ chỉnh)".
2. Chỉnh tham số (tải ρ, phí đầu, ngân sách, tỷ lệ RBF, kích thước, γ, số seed, dung lượng khối C…).
3. Bấm **▶️ Chạy mô phỏng**, xem biểu đồ + kết luận tự động, tải `.csv` (kết quả) và `.json` (cấu hình đã chạy).

**Thời gian chạy:** với C = 1.000.000 vB mỗi lượt ≈ vài giây đến chục giây (≈ 0,5–1 triệu giao dịch).
Để khám phá nhanh, chọn C = 100.000 vB (tải ρ giữ nguyên vì λ_tx tự co giãn theo C); số lượt chạy = số mức tham số × số seed.

## 3. Chạy test

```bash
pytest -v test_sim.py
# hoặc:  python -m unittest -v test_sim
```

Test kiểm chứng: P(Block) ≈ 0,09516; λ_tx = ρ·λ_b·C/E[v]; `F₀ = min(B, ⌈v·f₀⌉)`; chuỗi RBF 2000→2500→3125→3907;
ba điều kiện RBF; hết hạn khi `N_waited > d`; Miner chọn tham lam (hòa phí → gửi sớm → mã nhỏ, bỏ qua giao dịch không vừa chỗ);
chọn nhanh (top-K) khớp 100% với duyệt tuần tự; bảo toàn giao dịch, dung lượng khối, tính tất định theo seed, CRN;
và xu hướng của H1, H2, H3.

## 4. Quyết định thiết kế khi tài liệu mâu thuẫn / chưa rõ

- **Quá hạn:** mục 2.2.4 (EXPIRED, loại khỏi Mempool) mâu thuẫn mục 2.4.3d (quá hạn vẫn chờ). Mặc định theo 2.4.3d
  (cần cho UR = N_in_mempool/N_total); bật tuỳ chọn _"Loại giao dịch quá hạn"_ để theo 2.2.4.
- **Hai chế độ quần thể:** `experiment` (Bảng 2.4c: d = 2 khối, ngân sách cố định) dùng cho H1–H3; `urgency`
  (mục 2.2.4: URGENT 20%/MEDIUM 50%/LOW 30%, Deadline 20/60/240 phút = 2/6/24 khối, trần phí Uniform, phí đầu theo P90+1/P50/1)
  dùng ở "Chạy đơn".
- **H1:** nếu mọi giao dịch cùng một mức phí thì phí không tạo ưu tiên (FIFO). Vì vậy mỗi giao dịch được gán ngẫu nhiên một
  trong các mức phí (2/10/30 sat/vB) trong cùng thị trường, rồi so sánh theo nhóm phí.
- **H2:** mặc định thị trường hỗn hợp (50% RBF) so sánh hai nhóm trong cùng lượt chạy; có tuỳ chọn hai thị trường riêng (0% vs 100%).
  Ngân sách 3.000/8.000/20.000 sat với 200 vB ứng với trần 15/40/100 sat/vB.
- **H3-3B:** tài liệu không nêu tỷ lệ RBF; mặc định 70% (chỉnh được).
- **Thời gian xác nhận:** tính từ `a_i = t` đến cuối bước `c_i = t + 1` (mục 2.4.3d); đơn vị phút và số khối.
  Ngoài W̄ chỉ trên giao dịch đã xác nhận (đúng tài liệu), còn có phiên bản _có kiểm duyệt_ (giao dịch chưa xác nhận tính đến cuối kỳ)
  vì W̄ theo tài liệu bị thiên lệch thấp khi mạng tắc nghẽn.
- **DSR / tồn đọng tại Deadline:** chỉ tính mẫu đã theo dõi đủ đến mốc Deadline (mục 2.3.9).
- **Phí biên:** thống kê trên "khối đầy" (lấp đầy ≥ 99%); vận tốc phí biên `v_f` tính giữa hai khối liên tiếp, đơn vị (sat/vB)/phút.
- **Dòng ngẫu nhiên độc lập** (đến / khối / gán nhóm) cho phép dùng chung số ngẫu nhiên (CRN) giữa các kịch bản cùng seed.
# abm--BTC--fee
