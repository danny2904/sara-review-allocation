# ARGUMENT — vera (Stage 0.5)

> Một trang, không hơn. **Dựng lại 2026-12-17** từ `docs/DECISIONS.md` §3/§17, §2.5 của bản thảo và
> `notes/` — dự án chưa có file này trước lượt nộp nên đây là bản ghi lập luận chứ không phải bản đề xuất mới.
> Claim không có bằng chứng đo được thì hạ xuống câu hỏi hoặc bỏ; cả ba claim dưới đây đều đã có số đo trong
> `stats.json` / `numbers/` và trong bài (pointer ở `Bằng chứng dự định`).

## RQ (một câu, không xuống dòng)

Dưới một người review trả về một mẫu (draw) từ phân phối annotation và một ngân sách review cố định, giá trị của một slot review có phục hồi được từ thông tin deployment đã có — trạng thái của detector và mức bất đồng của ensemble — tốt hơn các rule xếp hàng theo uncertainty không?

## Claim 1 — giá trị của một slot review là đại lượng có dấu, dấu do tỉ lệ annotation so với ngưỡng tỉ số chi phí quyết định (f* = c_FP / (c_FN + c_FP))

- **Bằng chứng dự định:** Proposition 1 (Section 3.2), chứng minh ở Appendix A; đối chiếu closed form với reviewer Monte-Carlo trên lưới 26 điểm (Section 3.2); `scripts/verify_printed_equations.py` (numpy, 26 điểm).
- **Điều kiện đo được:** sign mismatch giữa closed form và Monte-Carlo reviewer trên lưới 26 điểm = 0; deviation lấy mẫu lớn nhất ≤ 0.2 tại ô phương sai lớn nhất; closed form đổi dấu đúng tại f* = 0.166667 trên ma trận 5:1; giá trị in ra (+10, +2, −2) tại ba trường hợp biên.
- **Giả định ngầm:** reviewer độc lập theo từng item và mỗi slot là một draw; ma trận chi phí là hyperparameter không phải harm đo được (ghi ở §4.1 và §7).
- **Falsifier:** tồn tại một điểm trên lưới mà dấu của kỳ vọng đo bằng Monte-Carlo trái dấu closed form, hoặc slot value đơn điệu theo uncertainty trên cùng hai tập — khi đó proposition sai và cách giá trị bị đóng khung sai.
- **Verdict:** PASS

## Claim 2 — một estimator dùng feature deployable (U+D) thắng entropy tại ngân sách khớp trên Civil Comments (+0.257 [+0.142, +0.383] tại 10%, vượt MDE 0.175), còn trên HateXplain dương nhưng chưa phân định (+0.334 [−0.028, +0.667], MDE 0.493)

- **Bằng chứng dự định:** Section 5.2, Table 4; `stats.json` (Stage B, 4.000 resamples paired bootstrap); gate đăng ký trước ở §4.4 (`Pr_boot(Δ > 0) ≥ 0.95`, dấu dương đồng nhất ở 5% và 20%).
- **Điều kiện đo được:** điểm khác biệt gain per slot so với entropy kèm 95% paired-bootstrap interval và MDE = 2.8 SD của paired difference (80% power); thắng khi dương ở ba budget (5/10/20%), vượt MDE tại 10%, `Pr_boot(Δ > 0) ≥ 0.95`; HateXplain báo unresolved nếu |Δ| < MDE.
- **Giả định ngầm:** family và hyperparameter chọn trên validation (five-fold CV theo endpoint); interval resample item, không mang training variation (một fit/member) — ghi ở §4.4, §7, Appendix E.
- **Falsifier:** Δ so với entropy ≤ 0 tại 10% trên Civil Comments, hoặc nằm trong MDE ở mọi budget trên cả hai tập, hoặc estimator vượt entropy chỉ nhờ feature cần label (ceiling tier).
- **Verdict:** PASS

## Claim 3 — khoảng hai tầng (ceiling annotation-informed so với deployable) đo được 36.3 điểm (Civil Comments) và 43.0 điểm (HateXplain) tại 10%, và lợi thế deployable phụ thuộc mô hình reviewer được khai

- **Bằng chứng dự định:** Section 5.3 (Table 4), Section 5.4 (Table 6, Table D.1–D.3); `stats.json` headroom closed; `numbers/` cho cell reviewer consensus.
- **Điều kiện đo được:** headroom closed của deployable tier và ceiling tier tại 10% trên hai tập (đơn vị % của gap theo oracle), hiệu = two-tier gap; cell consensus trên Civil Comments so với MDE của chính nó; cell reviewer model báo kèm `Pr_boot(Δ > 0)`.
- **Giả định ngầm:** ceiling=của annotation cần label tout court nên là bound chẩn đoán, không deployable; cell consensus dưới MDE thì phần deployable có thể mất lợi thế (đã ghi trong caption Fig. 6).
- **Falsifier:** ceiling không cao hơn deployable tại 10% trên một tập (gap ≤ 0), hoặc cell reviewer consensus trên Civil Comments vượt MDE dương — khi đó tuyên bố "phụ thuộc reviewer model" đổi nghĩa.
- **Verdict:** PASS

## Prior work — claim này phải đứng cạnh ai

| Paper (DOI) | Họ làm gì | Claim này khác ở đâu | Đã đọc full-text? |
|---|---|---|---|
| Bachar et al., 2026 (10.65109/kwgx1235) | escalation bằng performance predictor trên tín hiệu nội bộ của model, một trade-off toàn cục | một draw của annotation trở thành quyết định; slot value có dấu và hai tầng đo được; thành phần hàng đợi được báo | có (CEUR/DBLP record + abstract; §2.5) |
| Annamoradnejad et al., 2022 (10.1016/j.ins.2022.03.085) | dự đoán hành động kiểm duyệt từ nhiều view nội dung | routing là bài toán dự đoán, không phải định giá một slot review | có (abstract + §2.4) |
| Howard, 1966 (10.1109/tssc.1966.300074) | lý thuyết giá trị thông tin: giá trị của việc quan sát trong kỳ vọng | ở đây quan sát là một draw trở thành quyết định nên dấu của giá trị phụ thuộc quyết định model đã chọn | có (abstract + §2.1) |
| Chow, 1970 (10.1109/tit.1970.1054406) | reject option tối ưu theo ngưỡng | thay rule xếp hàng theo uncertainty bằng mục tiêu có dấu; entropy là reference chứ không là định nghĩa | có (abstract + §2.1) |

## Cửa phản chứng (từ archetype đã chốt ở intake)

Archetype **A1** (method): claim thắng phải là câu thắng comparator không negation + so với reference miễn phí mạnh nhất (entropy) tại ngân sách khớp; cửa phản chứng là (i) Δ ≤ 0 tại budget đăng ký (§4.4) và (ii) interval/MDE báo beside. Trên HateXplain bài trả unresolved, không hạ gate sau khi thấy số.

## Audit log (`critical-thinking`)

> File dựng lại sau khi kết quả đã có; audit log ghi các điểm yếu đã biết, không chấm lại quá trình viết.

| # | nhãn | claim | ghi chú | PASS/FAIL |
|---|---|---|---|---|
| 1 | [ASSUME] | Claim 2 | một fit/member (seed 42): interval item-level không nói training variation; Appendix E cho thấy một fit XLM-R thoái hoá (AP 0.306 vs 0.675) | ⚠ ghi trong §7 + Appendix E |
| 2 | [ASSUME] | Claim 3 | ma trận chi phí là hyperparameter, không phải harm đo được; f*/Prop. 1 chỉ cho binary, HateXplain dùng kỳ vọng ba lớp | ⚠ ghi §4.1 + §7 |
| 3 | [GAP] | Claim 2 | lợi thế trên HateXplain chưa phân định — claim hạ xuống "positive but unresolved", không đòi second confirmed dataset | đã hạ cấp (abstract + §5.2) |
| 4 | [LEAP] | Claim 1 | reviewer một draw ≠ annotator thật; reviewer có fatigue/escalation có thể đổi kết luận, chỉ nêu future work | ⚠ ghi §7 |
| 5 | [FALLACY] | Claim 2 | không có | PASS |

## Kết luận Stage 0.5

- PASS: 3 · Hạ cấp: 1 · Bỏ: 0
- Ba chỗ yếu nhất: một fit/member; ma trận chi phí là hyperparameter; HateXplain unresolved tại 10%.
- Quyết định liên quan đã ghi vào `docs/DECISIONS.md`: §3 (prior art), §17 (scoop-check), §31 (c³/đóng khung claim), §2026-12-17 (record dựng bù hai file này).
