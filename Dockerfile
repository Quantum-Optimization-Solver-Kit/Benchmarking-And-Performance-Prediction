# Two-stage build.
#
# The builder installs IBM CPLEX Optimization Studio and compiles the MIPfeature
# explanatory-variable calculator against it. The runtime stage keeps only what
# the pipeline actually executes: the CPLEX command-line solver and the compiled
# calculator.
#
# The installer is not redistributable, so it is not in the repository. Obtain
# cplex_studio2211.linux_x86_64.bin from the IBM Academic Initiative and place it
# in vendor/ before building. See vendor/README.md.

ARG CPLEX_INSTALLER=cplex_studio2211.linux_x86_64.bin
ARG CPLEX_ROOT=/opt/ibm/ILOG/CPLEX_Studio2211
ARG CPLEX_ARCH=x86-64_linux


FROM debian:bookworm-slim AS builder

ARG CPLEX_INSTALLER
ARG CPLEX_ROOT
ARG CPLEX_ARCH

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential default-jre && \
    rm -rf /var/lib/apt/lists/*

COPY vendor/${CPLEX_INSTALLER} /tmp/cplex_installer.bin

# Silent, unattended install. LICENSE_ACCEPTED is required by the installer and
# records that you accepted IBM's terms.
RUN chmod +x /tmp/cplex_installer.bin && \
    /tmp/cplex_installer.bin \
        -f /dev/null \
        -i silent \
        -DLICENSE_ACCEPTED=TRUE \
        -DUSER_INSTALL_DIR=${CPLEX_ROOT} && \
    rm -f /tmp/cplex_installer.bin && \
    test -x ${CPLEX_ROOT}/cplex/bin/${CPLEX_ARCH}/cplex

# Build MIPfeature. It links CPLEX statically.
COPY tools/mip-feature-calculator /build/mip-feature-calculator
RUN make -C /build/mip-feature-calculator \
        CPLEXDIR=${CPLEX_ROOT}/cplex \
        SYSTEM=${CPLEX_ARCH} && \
    test -x /build/mip-feature-calculator/MIPfeature


FROM python:3.12-slim AS runtime

ARG CPLEX_ROOT
ARG CPLEX_ARCH

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH="/app/src:/app"

COPY --from=builder ${CPLEX_ROOT}/cplex/bin/${CPLEX_ARCH}/ /opt/cplex/bin/
ENV PATH="/opt/cplex/bin:${PATH}"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=builder /build/mip-feature-calculator/MIPfeature /app/tools/MIPfeature

COPY src/ ./src/
COPY scripts/ ./scripts/
# The experiment definitions. They are the pipeline's parameters, so they belong in
# the image beside the code that reads them.
COPY experiments/ ./experiments/

RUN chmod +x scripts/*.sh

RUN cplex -c "quit" > /dev/null && /app/tools/MIPfeature 2>&1 | grep -q "Usage:"
