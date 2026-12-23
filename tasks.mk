# Makefile — các lệnh hay dùng. Chạy: make <target>
# Mục tiêu: gõ một lệnh ngắn thay vì nhớ đường dẫn script dài.

.PHONY: help setup etl graph baseline train-l1 repro train-rq4 train-shuffle report analysis explain explain-sanity explain-compare explain-best ablation ablation-graph ablation-nofilter report-ablation report-final analysis-ablation translate-export translate-check test api clean

help:          ## Liệt kê các lệnh
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

setup:         ## Tạo venv + cài dependencies (CPU)
	python3 -m venv .venv
	. .venv/bin/activate && pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

etl:           ## Lọc CS subset + cạnh phụ từ raw -> Parquet (đo peak RAM)
	/usr/bin/time -v python -I src/etl/filter_cs.py --config configs/data.yaml
	/usr/bin/time -v python -I src/etl/build_edges.py --config configs/graph.yaml --data-config configs/data.yaml
	/usr/bin/time -v python -I src/etl/build_nodes.py --config configs/graph.yaml --data-config configs/data.yaml

graph:         ## Build HeteroData + temporal split
	python src/etl/build_graph.py --config configs/graph.yaml
	python src/graph/split.py --config configs/split.yaml

baseline:      ## Chạy baseline Popularity + Course-order qua khung đánh giá
	python src/train/run.py --model popularity   --config configs/model_rgcn.yaml
	python src/train/run.py --model course_order --config configs/model_rgcn.yaml
	python src/train/run.py --model content_based --config configs/model_rgcn.yaml

# Bảng L1: 4 model GNN × L1_SEEDS. 1 run ≈ 2–3 phút CPU → cả bảng ≈ 1 giờ; chạy nền.
# Mặc định GHI ĐÈ artifacts/<model>_wd0_s*; đặt L1_TAG khác để giữ bản cũ, vd L1_TAG=repro.
L1_SEEDS ?= 42 1 2 3 4
L1_TAG ?= wd0
train-l1:      ## Train lại 4 model GNN của bảng L1 × L1_SEEDS → artifacts/{rgcn,lightgcn,gcn_homogeneous,rgcn_sv}_$(L1_TAG)_s*
	for s in $(L1_SEEDS); do \
	  python src/train/run.py --model rgcn     --seed $$s --tag $(L1_TAG)_s$$s --no-log && \
	  python src/train/run.py --model lightgcn --seed $$s --tag $(L1_TAG)_s$$s --no-log && \
	  python src/train/run.py --model rgcn     --seed $$s --tag $(L1_TAG)_s$$s --no-log --set model.homogeneous=true && \
	  python src/train/run.py --model rgcn     --seed $$s --tag sv_$(L1_TAG)_s$$s --no-log --set 'model.relations=[watched]' || exit 1; \
	done

repro:         ## Tái lập: train R-GCN seed 42 vào rgcn_repro_s42 rồi so R@10 với rgcn_wd0_s42 (KHÔNG ghi đè)
	python src/train/run.py --model rgcn --seed 42 --tag repro_s42 --no-log
	python -c "import json; f=lambda r: json.load(open(f'artifacts/{r}/metrics.json')); \
	a, b = f('rgcn_wd0_s42'), f('rgcn_repro_s42'); \
	[print(f\"{p:5s} R@10 cũ {a['results'][p]['global']['recall@10']:.4f} ({a['git']})  mới {b['results'][p]['global']['recall@10']:.4f} ({b['git']})\") for p in ('val', 'test')]"

# RQ4 (thiết kế chốt 2026-12-06: docs/methodology.md "RQ4"). So với rgcn_wd0_s* — cùng seed, chỉ đổi cờ watch_split.
RQ4_SEEDS ?= 42 1 2 3 4
train-rq4:     ## RQ4: R-GCN tách watched_full / watched_partial (coverage ≥ 0,5) × RQ4_SEEDS → artifacts/rgcn_ws50_wd0_s*
	for s in $(RQ4_SEEDS); do \
	  python src/train/run.py --model rgcn --seed $$s --tag ws50_wd0_s$$s --no-log --set model.watch_split=0.5 || exit 1; \
	done

# Đối chứng nội dung đồ thị (docs/methodology.md "Đồ thị xáo trộn"): covers + contains nối lại giữ bậc, seed xáo = seed train
train-shuffle: ## R-GCN trên đồ thị tri thức xáo trộn × ABL_SEEDS → artifacts/rgcn_shuffle_wd0_s* (báo cáo: report.py --shuffle)
	for s in $(ABL_SEEDS); do \
	  python src/train/run.py --model rgcn --seed $$s --tag shuffle_wd0_s$$s --no-log --set model.shuffle_static=$$s || exit 1; \
	done

# W09 ablation (thiết kế: docs/methodology.md "W09 — Ablation quan hệ"). 1 run ≈ 2,5 phút CPU; chạy nền khi nhiều seed.
ABL_SEEDS ?= 42 1 2 3 4
ablation:      ## W09-A: bỏ từng quan hệ (covers / enrolled_in / contains) × ABL_SEEDS → artifacts/rgcn_no*_wd0_s*
	for s in $(ABL_SEEDS); do \
	  python src/train/run.py --model rgcn --seed $$s --tag nocovers_wd0_s$$s --no-log --set 'model.relations=[watched, enrolled_in, contains]' && \
	  python src/train/run.py --model rgcn --seed $$s --tag noenroll_wd0_s$$s --no-log --set 'model.relations=[watched, covers, contains]' && \
	  python src/train/run.py --model rgcn --seed $$s --tag nocontains_wd0_s$$s --no-log --set 'model.relations=[watched, covers, enrolled_in]' || exit 1; \
	done

ABL_DIR = data/processed/ablation_nofilter
ablation-graph: ## W09-B: graph + split KHÔNG lọc concept vào $(ABL_DIR) (không ghi đè graph chính)
	python src/etl/build_graph.py --max-concept-degree none --out-dir $(ABL_DIR)
	python src/graph/split.py --processed-dir $(ABL_DIR) --splits-dir $(ABL_DIR)/splits

ablation-nofilter: ## W09-B: R-GCN trên graph không lọc concept × ABL_SEEDS → artifacts/rgcn_nofilter_wd0_s*
	for s in $(ABL_SEEDS); do \
	  python src/train/run.py --model rgcn --seed $$s --tag nofilter_wd0_s$$s --no-log --set splits_dir=$(ABL_DIR)/splits || exit 1; \
	done

report:        ## Tổng hợp bảng L1 từ artifacts (5 seed) → artifacts/report_L1.md
	python src/eval/report.py

report-ablation: ## W09: bảng ablation áp tiêu chí chốt trước → artifacts/report_W09_ablation.md
	python src/eval/report.py --ablation

report-final:  ## W09: kiểm định cuối (Holm) + kiểm thống nhất docs ↔ artifacts → artifacts/report_final.md
	python src/eval/report.py --final

analysis-ablation: ## W09: phân tích lỗi + cold-start theo ablation → artifacts/analysis_W09.md
	python src/eval/analysis.py --ablation

analysis:      ## Phân tích RQ1–RQ3 từ model.pt đã train (không train lại) → artifacts/analysis_W05.md
	python src/eval/analysis.py

# W06 — chạy theo thứ tự: explain → explain-sanity → explain-compare → explain-best.
# Mỗi bước fidelity ~1 giờ CPU, lưu dần + chạy tiếp được (chạy lại cùng lệnh sau khi bị ngắt).
# Seed khác: make -f tasks.mk explain RUN=rgcn_wd0_s1 TAG=_s1 EXPLAIN_ARGS="--n-users 50 --no-rank"
RUN ?=
TAG ?=
EXPLAIN_ARGS ?=
EXPLAIN = python src/eval/explain.py $(if $(RUN),--run $(RUN)) $(EXPLAIN_ARGS)

explain:       ## W06: correctness + fidelity (deletion test) → artifacts/explain_W06<TAG>.md
	$(EXPLAIN) --tag "$(TAG)"

explain-sanity: ## W06: sanity check — CÙNG đường, chấm bằng model CHƯA train (bỏ Δrank)
	$(EXPLAIN) --untrained --no-rank --tag "$(TAG)_untrained"

explain-compare: ## W06: % faithful đã train vs chưa train → artifacts/explain_W06<TAG>_sanity.md
	python src/eval/explain.py --compare --tag "$(TAG)"

explain-best:  ## W06: đường tốt nhất + câu giải thích → artifacts/explain_examples_W06<TAG>.md
	$(EXPLAIN) --best --tag "$(TAG)"

translate-export: ## W07: thêm đoạn tiếng Trung CHƯA dịch (sinh viên demo) vào src/serving/translations_vi.csv
	python src/serving/translate.py export

translate-check: ## W07: báo số đoạn còn trống / trùng trong bảng dịch
	python src/serving/translate.py check

test:          ## Chạy toàn bộ test (BẮT BUỘC: leakage phải pass)
	pytest -v

api:           ## Chạy FastAPI dev server
	uvicorn src.serving.api:app --reload --host 127.0.0.1 --port 8000

clean:         ## Xóa file tạm Python (KHÔNG xóa data/)
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache
