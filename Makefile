.PHONY: setup test lint download train demo
setup:
	python -m pip install -r requirements.txt
test:
	python -m pytest -q
lint:
	python -m ruff check src tests --select E9,F63,F7,F82,F401
download:
	python -m src.download
train:
	python -m src.train --data data/summary_stats.csv --kind official --output artifacts/historical
demo:
	python -m src.demo all --data data/summary_stats.csv --artifact artifacts/historical --output outputs/historical
