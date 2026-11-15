# Makefile — các lệnh hay dùng. Chạy: make <target>
# Mục tiêu: gõ một lệnh ngắn thay vì nhớ đường dẫn script dài.

.PHONY: help setup etl graph baseline report analysis explain test api clean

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

explain:       ## Giải thích top-K gợi ý R-GCN: correctness (+ fidelity từ W06 task 3)
	python src/eval/explain.py

test:          ## Chạy toàn bộ test (BẮT BUỘC: leakage phải pass)
	pytest -v

api:           ## Chạy FastAPI dev server
	uvicorn src.serving.api:app --reload --host 127.0.0.1 --port 8000

clean:         ## Xóa file tạm Python (KHÔNG xóa data/)
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache
