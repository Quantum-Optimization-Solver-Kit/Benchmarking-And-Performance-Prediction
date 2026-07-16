.PHONY: build all dataset features runtimes ml evaluate predict test clean runs show-current use-current experiments

# The developer interface. Every target runs a stage script inside the container;
#
#   make build
#   make all                                       # the default experiment
#   make all EXPERIMENT=experiments/toy.toml       # toy example
#   make all EXPERIMENT=experiments/mip-cplex-runtime-smoke.toml
#   make runtimes SOLVER=cplex                     # one stage, one solver
#   make ml RUN_ID=20260713-...                    # re-run a stage against an earlier run
#

IMAGE ?= performance-ml-pipeline:latest

PLATFORM ?= linux/amd64

# Which experiment.
EXPERIMENT ?= experiments/mip-cplex-runtime.toml

RUN_ID ?=
# Empty means "every solver / task the config declares".
SOLVER ?=
TASK   ?=

INSTANCE   ?=
MODEL      ?=
OUTPUT_CSV ?=

RUN_ENV := -e EXPERIMENT=$(strip $(EXPERIMENT))
RUN_ENV += $(if $(strip $(RUN_ID)),-e RUN_ID=$(strip $(RUN_ID)),)
RUN_ENV += $(if $(strip $(SOLVER)),-e SOLVER=$(strip $(SOLVER)),)
RUN_ENV += $(if $(strip $(TASK)),-e TASK=$(strip $(TASK)),)

DOCKER_RUN = docker run --rm \
	  --platform $(PLATFORM) \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  $(RUN_ENV) \
	  $(IMAGE)

build:
	@if [ ! -f vendor/cplex_studio2211.linux_x86_64.bin ]; then \
	  echo "ERROR: vendor/cplex_studio2211.linux_x86_64.bin is missing."; \
	  echo "  CPLEX is needed both to compile MIPfeature and to run the MIP CPLEX solver."; \
	  echo "  See vendor/README.md."; \
	  exit 1; \
	fi
	docker build --platform $(PLATFORM) -t $(IMAGE) .

# Stage 1. Mints the RUN_ID, validates the whole experiment, records the instances.
dataset:
	$(DOCKER_RUN) ./scripts/build_dataset.sh

# Stage 2. The explanatory variables.
features:
	$(DOCKER_RUN) ./scripts/extract_features.sh

# Stage 3. The label.
runtimes:
	$(DOCKER_RUN) ./scripts/run_solver.sh

# Stage 4. One model per (task, solver).
ml:
	$(DOCKER_RUN) ./scripts/train_model.sh

# Stage 5. Scores and figures.
evaluate:
	$(DOCKER_RUN) ./scripts/evaluate.sh

# Stage 6. Use a trained model: predict for one new instance.
#
# Usage: make predict INSTANCE=/path/to/foo.lp [MODEL=results/<RUN_ID>/models/<task>/<solver>]
#
predict:
	@if [ -z "$(strip $(INSTANCE))" ]; then \
	  echo "Usage: make predict INSTANCE=/path/to/foo.lp [MODEL=<model dir>]"; \
	  exit 1; \
	fi
	@if [ ! -f "$(strip $(INSTANCE))" ]; then \
	  echo "ERROR: no such instance: $(strip $(INSTANCE))"; \
	  exit 1; \
	fi
	docker run --rm \
	  --platform $(PLATFORM) \
	  -v "$$(pwd)/data:/app/data" \
	  -v "$$(pwd)/results:/app/results" \
	  -v "$(abspath $(strip $(INSTANCE))):/app/input/$(notdir $(strip $(INSTANCE))):ro" \
	  $(RUN_ENV) \
	  -e INSTANCE="/app/input/$(notdir $(strip $(INSTANCE)))" \
	  -e MODEL="$(strip $(MODEL))" \
	  -e OUTPUT_CSV="$(strip $(OUTPUT_CSV))" \
	  $(IMAGE) ./scripts/predict.sh

# The whole pipeline under a single RUN_ID.
all: dataset features runtimes ml evaluate

test:
	PYTHONPATH=src pytest tests/ -q

# What can be passed as EXPERIMENT=.
experiments:
	@ls -1 experiments/*.toml

# Free disk space taken by dangling images.
clean:
	docker image prune -f

# List past runs, newest first.
runs:
	@if [ -d results ]; then \
	  ls -1 results/ 2>/dev/null | grep -E '^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$$' | sort -r; \
	else \
	  echo "(no results/ directory yet)"; \
	fi

# Point the follow-up stages at an earlier run.
# Usage: make use-current RUN_ID=20260424-153201-ab12cd
use-current:
	@if [ -z "$(strip $(RUN_ID))" ]; then \
	  echo "Usage: make use-current RUN_ID=<id>"; exit 1; \
	fi
	@if [ ! -d "results/$(strip $(RUN_ID))" ]; then \
	  echo "ERROR: results/$(strip $(RUN_ID)) does not exist. Known runs:"; \
	  $(MAKE) --no-print-directory runs; \
	  exit 1; \
	fi
	@echo "$(strip $(RUN_ID))" > results/.current_run
	@echo "Current run set to: $(strip $(RUN_ID))"

# Print the RUN_ID the follow-up stages would pick up by default.
show-current:
	@if [ -f results/.current_run ]; then \
	  cat results/.current_run; \
	else \
	  echo "(results/.current_run not set)"; \
	fi
