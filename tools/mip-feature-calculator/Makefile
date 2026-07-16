# Build the MIPfeature explanatory-variable calculator.
#
# The source uses only CPLEX's C callable library (<ilcplex/cplex.h>).

CPLEXDIR ?= /opt/ibm/ILOG/CPLEX_Studio2211/cplex
SYSTEM   ?= x86-64_linux
LIBFORMAT ?= static_pic

CXX      ?= g++
EXECNAME  = MIPfeature

CXXFLAGS  = -O3 -DNDEBUG -std=c++17 -I$(CPLEXDIR)/include
LDFLAGS   = -L$(CPLEXDIR)/lib/$(SYSTEM)/$(LIBFORMAT)
LDLIBS    = -lcplex -lm -lpthread -ldl

OBJ = comp_feat.o stopwatch.o

.PHONY: all clean

all: $(EXECNAME)

$(EXECNAME): $(OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJ) $(LDFLAGS) $(LDLIBS)

comp_feat.o: comp_feat.cpp comp_feat.h stopwatch.h
	$(CXX) $(CXXFLAGS) -c -o $@ comp_feat.cpp

stopwatch.o: stopwatch.cpp stopwatch.h
	$(CXX) $(CXXFLAGS) -c -o $@ stopwatch.cpp

clean:
	rm -f $(OBJ) $(EXECNAME)
