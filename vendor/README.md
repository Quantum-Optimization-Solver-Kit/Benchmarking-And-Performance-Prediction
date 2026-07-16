# vendor/

Third-party artefacts that cannot be redistributed and are therefore not tracked
in git.

## Required: IBM CPLEX Optimization Studio (full edition)

Place the Linux installer here, named exactly:

```
vendor/cplex_studio2211.linux_x86_64.bin
```

(For a different version, override `--build-arg CPLEX_INSTALLER=<file>`.)

## You need the *academic* edition, not the Community Edition

The Community Edition does not fail at install time and does not fail at start-up.
It fails only when handed a real model:

```
CPLEX Error  1016: Community Edition. Problem size limits exceeded.
```

## Why the version is pinned

`MIPfeature` reads a lot of its features by string-matching CPLEX's
human-readable log output (`processfile()` in
`tools/mip-feature-calculator/comp_feat.cpp`). A different CPLEX version can
change that log format, at which point those features could be invalid.
