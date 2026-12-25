# open-gpu-kernel-modules changes

This branch is the driver in daily use on one RTX 3080 Laptop (GA104) under macOS Tahoe 26.7. It embeds only the
GA10x GSP firmware, so it does not support Turing cards. It has not been tested on other hardware.

The submodule points to the official commit (620.70.06, e6a2e01). Apply these patches before building:

    git submodule update --init
    (cd open-gpu-kernel-modules && git am ../patches/open-gpu-kernel-modules/*.patch)
