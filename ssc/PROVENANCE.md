# Provenance

`ssc/` is Sirehna's Scientific Computing library (SSC), absorbed from
[`naval-group/scientific_computing`](https://github.com/naval-group/scientific_computing) at
`690f80f6a065dbea65d9423d03c96b3a50ebb1b5`. That repository is a fork of
[`sirehna/ssc`](https://github.com/sirehna/ssc) with no commits of its own, 1726 in all. It is
licensed under the EPL-2.0, in `LICENSE.md`; `Copyright.txt`, `copyright_notice.txt` and
`contributors` are its notices.

Only what xdyn compiles or includes was taken, and the tests SSC's CMake built for those modules:
264 of SSC's 660 files, each as upstream had it. `build.zig` is new: it
replaces SSC's CMake and `generate_module_header.sh`, whose umbrella headers it writes into the build
cache.

SSC's numerical code was f2c's translation of QUADPACK, `filon`, SLATEC and de Boor's `cubspl`. It
has been replaced: `interpolation/NotAKnotSpline.hpp` and `integrate/Filon.cpp` are new, and
`integrate/AdaptiveGaussKronrod.cpp` drives Boost.Math's Gauss-Kronrod.

The history before absorption is in the repositories above, and every change since is in this
one: `git blame` stops at the commit that added them.
