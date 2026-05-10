install:
	pip install -r requirements.txt

prepare:
	python main.py --prepare

train:
	python main.py --train

evaluate:
	python main.py --evaluate

all:
	python main.py --train
	python main.py --evaluate

api:
	python -m uvicorn app:app --reload