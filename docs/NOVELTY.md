# NOVELTY — VERA (Information Processing & Management, Q1)

Scoop record cho bài này: ba công trình gần nhất đã chiếm gì, bài này khác ở đâu. Dựng 2026-12-17 từ
`DECISIONS.md` §3/§17 + §2.5 của bản thảo (boundary với prior art), DOI lấy từ `refs/refs_registry.json`
(không gõ tay). Gate đọc file này: `novelty_gate.py --record docs/NOVELTY.md` (≥3 DOI + một dòng difference).

| nearest prior work | DOI | họ chiếm gì |
|---|---|---|
| Bachar et al. (2026), *LLM performance predictors: learning when to escalate in hybrid human–AI moderation* | 10.65109/kwgx1235 | escalation bằng performance predictor; một trade-off toàn cục trên tín hiệu nội bộ của model; không mô hình hoá phân phối annotation, không báo thành phần hàng đợi |
| Annamoradnejad et al. (2022), *Multi-view approach to suggest moderation actions* | 10.1016/j.ins.2022.03.085 | dự đoán hành động kiểm duyệt từ nội dung (nhiều view); routing là bài toán dự đoán, không định giá một slot review |
| Howard (1966), *Information value theory* | 10.1109/tssc.1966.300074 | giá trị của việc quan sát một biến ngẫu nhiên trong kỳ vọng; không có người review trả về một mẫu (draw) từ phân phối annotation trở thành quyết định |
| Chow (1970), *On optimum recognition error and reject tradeoff* | 10.1109/tit.1970.1054406 | tuỳ chọn từ chối (reject) tối ưu theo ngưỡng; cột mốc của các rule xếp hàng theo uncertainty mà bài này thay thế |

- Difference: unlike the uncertainty and escalation rules (rank by the model's own state, one global trade-off), this

  paper prices the review slot as a signed target under a pluralistic reviewer (a review returns one draw that
  becomes the decision), whose sign is fixed by the item's annotation fraction against the cost-ratio threshold
  `f* = c_FP / (c_FN + c_FP)`, and reports a deployable estimator beside the annotation-informed ceiling so the
  unreachable part is a measured two-tier gap rather than an assumption.

## Ghi chú

- Đây là record dựng bù ở vòng nộp (Stage 0.5 `docs/ARGUMENT.md` và `docs/NOVELTY.md` chưa có từ đầu dự án; hai
  file được tạo cùng ngày bằng cách đọc lại `DECISIONS.md`, §2.5 của bản thảo và registry). Nội dung không thêm
  claim mới: mọi dòng lấy từ câu đã có trong bài hoặc từ DOI đã verify trong registry.
- Các công trình xa hơn (selective classification, conformal risk control, deferral, annotation plurality) nằm ở
  §2.1–§2.4 của bản thảo; bảng trên chỉ giữ những công trình phải đứng cạnh để claim novelty đứng vững.
