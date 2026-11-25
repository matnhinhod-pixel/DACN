# Makefile — các lệnh hay dùng. Chạy: make <target>
# Mục tiêu: gõ một lệnh ngắn thay vì nhớ đường dẫn script dài.

.PHONY: help setup etl graph baseline report analysis explain explain-sanity explain-compare explain-best translate-export translate-check test api clean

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

report:        ## Tổng hợp bảng L1 từ artifacts (5 seed) → artifacts/report_L1.md
	python src/eval/report.py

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
