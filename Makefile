.PHONY: install test data train-breast notebooks all
install: ; pip install -r requirements.txt && pip install -e .
test: ; pytest -q
data: ; python scripts/setup_data.py $(ZIP)          # make data ZIP=path/to/prepared_data.zip
train-breast: ; python scripts/train_breast.py --stage nested && python scripts/train_breast.py --stage temporal && python scripts/train_breast.py --stage final
notebooks: ; cd tools && for n in 01 02 03 04 05 06 07 08; do python nb$$n.py || exit 1; done
all: install test data train-breast notebooks
