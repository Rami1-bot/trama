.PHONY: setup setup-all data ibm test api web clean-data

setup:            ## Dependencias de la Fase 1 y de desarrollo
	pip install -e ".[dev]"

setup-all:        ## Todas las dependencias (modelo, GA, agentes, API)
	pip install -e ".[dev,model,ga,agents,api]"

data:             ## Fuentes → Bronze → Silver → Gold
	cd pipelines && python run_all.py

ibm:              ## IBM AML: descargar, pasar a Silver y explorar (SIZE=HI-Small por defecto)
	python pipelines/ingest_ibm_aml.py --size $(or $(SIZE),HI-Small) --download --to-silver --explore --build

test:
	pytest -q

api:              ## API en http://localhost:8000
	uvicorn api.main:app --reload

web:              ## Web en http://localhost:3000
	cd web && npm install && npm run dev

clean-data:
	rm -rf data/bronze/* data/silver/* data/gold/*
	touch data/bronze/.gitkeep data/silver/.gitkeep data/gold/.gitkeep
